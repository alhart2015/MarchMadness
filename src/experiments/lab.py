"""Fast LOSO lab for model experiments (research/nn-loop).

Precomputes every training row once (tournament games and late-season
regular-season games, both orientations) with its feature diffs, label,
point margin, season and team IDs, so a holdout is array slicing. Row
selection, weights and median fill follow src.models.loso.fit_on_seasons
exactly; check_against_production() verifies that on the real pipeline.

A model is fit_predict(tr: Split, Xte: np.ndarray) -> P(row's team A wins)
for the holdout field's pairs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src.config import data_path, first_season
from src.features.stage1 import SUPPLEMENTAL_WEIGHT, FeatureSet
from src.score_chalk_brackets import score_pairwise_path

FEB_CUTOFF = 90


@dataclass
class Split:
    X: np.ndarray          # median-filled diffs
    y: np.ndarray
    w: np.ndarray
    season: np.ndarray
    margin: np.ndarray     # points, from row team A's perspective
    is_tourney: np.ndarray
    a: np.ndarray          # TeamIDs
    b: np.ndarray
    medians: np.ndarray = field(default=None)


@dataclass
class Lab:
    fs: FeatureSet
    rows: dict                    # arrays over all candidate rows
    fields: dict                  # season -> (team ids, raw feature matrix)
    tourney_games: pd.DataFrame   # Season >= first_season

    @classmethod
    def build(cls, fs: FeatureSet) -> "Lab":
        fm = fs.feature_matrix
        idx = {(int(s), int(t)): i for i, (s, t) in enumerate(zip(fm.Season, fm.TeamID))}
        F = fm[fs.feature_cols].to_numpy(float)
        mania = data_path("mania_dir")
        tc = pd.read_csv(mania / "MNCAATourneyCompactResults.csv")
        rd = pd.read_csv(mania / "MRegularSeasonDetailedResults.csv")
        score = {}
        for df in (tc, rd):
            for s, d, w, l, ws, ls in zip(df.Season, df.DayNum, df.WTeamID, df.LTeamID, df.WScore, df.LScore):
                score[(s, d, w, l)] = ws - ls

        def games(df, tourney):
            out = []
            for s, d, w, l in zip(df.Season, df.DayNum, df.WTeamID, df.LTeamID):
                iw, il = idx.get((int(s), int(w))), idx.get((int(s), int(l)))
                if iw is None or il is None:
                    continue
                m = score.get((s, d, w, l), np.nan)
                out.append((iw, il, int(s), int(w), int(l), m, tourney, int(d)))
            return out

        reg = fs.regular_results
        g = games(fs.tourney, True) + games(reg, False)
        iw, il, s, w, l, m, t, day = (np.array(c) for c in zip(*g))
        # two rows per game, winner first (as build_matchup_data)
        rows = {
            "X": np.empty((2 * len(g), F.shape[1])), "y": np.tile([1, 0], len(g)),
            "season": np.repeat(s, 2), "margin": np.empty(2 * len(g)),
            "is_tourney": np.repeat(t, 2), "day": np.repeat(day, 2), "a": np.empty(2 * len(g), int), "b": np.empty(2 * len(g), int),
        }
        rows["X"][0::2], rows["X"][1::2] = F[iw] - F[il], F[il] - F[iw]
        rows["margin"][0::2], rows["margin"][1::2] = m, -m
        rows["a"][0::2], rows["a"][1::2] = w, l
        rows["b"][0::2], rows["b"][1::2] = l, w
        fields = {}
        for season, grp in fs.tourney.groupby("Season"):
            teams = sorted(set(grp.WTeamID) | set(grp.LTeamID))
            fields[int(season)] = teams
        tg = fs.tourney[fs.tourney.Season >= first_season()]
        return cls(fs, rows, fields, tg)

    def holdouts(self):
        return sorted(s for s in self.tourney_games.Season.unique())

    def train_split(self, holdout: int, supplemental_weight=SUPPLEMENTAL_WEIGHT,
                    min_day: int = FEB_CUTOFF, top_only: bool = True,
                    holdout_regular: bool = False, recency_tau: float | None = None,
                    forward_only: bool = False) -> Split:
        """Production rows by default (fit_on_seasons): regular-season games
        from day 90 between teams in the training seasons' top-80 sets."""
        r = self.rows
        train_seasons = (set(self.fs.tourney.Season.unique()) | set(self.fs.regular_results.Season.unique())) - {holdout}
        if forward_only:  # a real forecast: only seasons before the target
            train_seasons = {s for s in train_seasons if s < holdout}
        top = set()
        for s in self.fs.tourney.Season.unique():
            if s in train_seasons:
                top |= self.fs.top_n_by_season.get(int(s), set())
        in_train = np.isin(r["season"], list(train_seasons))
        reg_ok = (r["day"] >= min_day) & ((np.isin(r["a"], list(top)) & np.isin(r["b"], list(top))) | (not top_only))
        mask = in_train & (r["is_tourney"] | reg_ok)
        if holdout_regular:
            # the holdout season's own regular-season games: all played before
            # its tournament, so a real forecast has them
            mask |= (r["season"] == holdout) & ~r["is_tourney"] & reg_ok
        # match fit_on_seasons row order: all tournament rows, then supplemental
        order = np.concatenate([np.flatnonzero(mask & r["is_tourney"]), np.flatnonzero(mask & ~r["is_tourney"])])
        X = r["X"][order]
        med = np.nanmedian(X, axis=0)
        X = np.where(np.isnan(X), med, X)
        w = np.where(r["is_tourney"][order], 1.0, supplemental_weight)
        if recency_tau:
            w = w * np.exp(-np.abs(r["season"][order] - holdout) / recency_tau)
        return Split(X, r["y"][order], w, r["season"][order], r["margin"][order],
                     r["is_tourney"][order], r["a"][order], r["b"][order], med)

    def field_pairs(self, season: int, medians: np.ndarray):
        fm = self.fs.feature_matrix
        fm = fm[fm.Season == season].set_index("TeamID")
        teams = [t for t in self.fields[season] if t in fm.index]
        F = fm.loc[teams, self.fs.feature_cols].to_numpy(float)
        ia, ib = np.triu_indices(len(teams), 1)
        X = F[ia] - F[ib]
        X = np.where(np.isnan(X), medians, X)
        return np.array(teams)[ia], np.array(teams)[ib], X

    def run(self, fit_predict, holdouts=None, verbose=True, **split_kw) -> pd.DataFrame:
        out = []
        t0 = time.time()
        for h in holdouts or self.holdouts():
            tr = self.train_split(h, **split_kw)
            a, b, Xte = self.field_pairs(h, tr.medians)
            p = fit_predict(tr, Xte, holdout=h, a=a, b=b)
            out.append(pd.DataFrame({"season": h, "team_a": a, "team_b": b, "p_a_wins": p}))
            if verbose:
                print(f"  holdout {h} ({time.time() - t0:.0f}s)", flush=True)
        return pd.concat(out, ignore_index=True)


def game_probs(pw: pd.DataFrame) -> np.ndarray:
    res = pd.read_csv(data_path("mania_dir") / "MNCAATourneyCompactResults.csv")
    look = {(s, a, b): p for s, a, b, p in zip(pw.season, pw.team_a, pw.team_b, pw.p_a_wins)}
    q = []
    for s, w, l in zip(res.Season, res.WTeamID, res.LTeamID):
        a, b = min(w, l), max(w, l)
        p = look.get((s, a, b))
        if p is not None:
            q.append(p if a == w else 1 - p)
    return np.clip(np.array(q), 1e-6, 1 - 1e-6)


def metrics(pw: pd.DataFrame, path=None) -> dict:
    q = game_probs(pw)
    fav = np.maximum(q, 1 - q); won = (q >= 0.5).astype(float)
    bins = np.minimum((fav - 0.5) // 0.05, 9).astype(int)
    ece = sum(abs(fav[bins == k].mean() - won[bins == k].mean()) * (bins == k).mean()
              for k in range(10) if (bins == k).any())
    out = {"games": len(q), "ll": float(-np.log(q).mean()), "acc": float((q > 0.5).mean()), "ece": float(ece)}
    if path is not None:
        pw.to_csv(path, index=False)
        out["brkt"] = score_pairwise_path(path)["total_pts"]
    return out
