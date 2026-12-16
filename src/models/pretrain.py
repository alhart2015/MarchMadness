"""The pretrained offense/defense network, the third member of v6 (#69).

Each team's as-of-date ratings (src.features.asof) go through an
offense tower and a defense tower. A's points are
    mu + O(A) + D(B) + home x site + mix(o-embedding A, d-embedding B),
and B's by swapping roles, so the expected margin is exactly antisymmetric.
Trained on both scores (as margin and total, each Gaussian with a learned
spread) and, optionally, on the closing line as a second look at the
expected margin.

Training games are regular-season only, so one network serves every LOSO
holdout; a forecast of season S trains on seasons through S
(pretrained_member).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.features.asof import BOX, TOURNEY_VIEW_DAY, box_scores, build, feature_names, load_games
from src.models.loso import LAST_REGULAR_DAY
from src.models.mlp import default_device


@dataclass(frozen=True)
class ODConfig:
    hidden: int = 128
    emb: int = 16
    dropout: float = 0.1
    mix: bool = True          # False: purely additive offense + defense
    line_weight: float = 1.0  # 0: train on scores only
    score_weight: float = 1.0
    box_weight: float = 0.0   # > 0: also predict both teams' box-score stats (BOX)
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch: int = 2048
    epochs: int = 12


# Chosen on held-out regular seasons (docs/notes/2026-12-15-pretrain-od.md).
CONFIG = ODConfig(hidden=512, epochs=30)


class ODNet(nn.Module):
    def __init__(self, d: int, cfg: ODConfig):
        super().__init__()
        def tower():
            return nn.Sequential(nn.Linear(d, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout),
                                 nn.Linear(cfg.hidden, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout),
                                 nn.Linear(cfg.hidden, 1 + cfg.emb))
        self.off, self.dfn = tower(), tower()
        self.mixer = nn.Sequential(nn.Linear(2 * cfg.emb, 32), nn.GELU(), nn.Linear(32, 1)) if cfg.mix else None
        self.mu = nn.Parameter(torch.tensor(70.0))
        self.home = nn.Parameter(torch.tensor(1.5))
        self.log_s_margin = nn.Parameter(torch.tensor(np.log(11.0), dtype=torch.float32))
        self.log_s_total = nn.Parameter(torch.tensor(np.log(17.0), dtype=torch.float32))
        self.log_s_line = nn.Parameter(torch.tensor(np.log(3.0), dtype=torch.float32))
        # Last, so that a net without box heads draws the same random weights.
        if cfg.box_weight:
            self.box_head = nn.Linear(2 * cfg.emb, len(BOX))
            self.box_home = nn.Parameter(torch.zeros(len(BOX)))
            self.log_s_box = nn.Parameter(torch.zeros(len(BOX)))

    def _box(self, a, b, site):
        """Both teams' standardized box-score stats: each team's offense
        embedding with the other's defense embedding."""
        (oa, da), (ob, db) = a, b
        home = self.box_home * site[:, None]
        return (self.box_head(torch.cat([oa[:, 1:], db[:, 1:]], 1)) + home,
                self.box_head(torch.cat([ob[:, 1:], da[:, 1:]], 1)) - home)

    def team(self, x):
        """(offense, defense) outputs; column 0 of each is the team's scalar
        points added to its own / its opponent's score."""
        return self.off(x), self.dfn(x)

    def forward(self, xa, xb, site, with_box=False):
        """(a's points, b's points), plus box()'s two outputs if with_box."""
        (oa, da), (ob, db) = self.team(xa), self.team(xb)
        pa = self.mu + oa[:, 0] + db[:, 0] + self.home * site
        pb = self.mu + ob[:, 0] + da[:, 0] - self.home * site
        if self.mixer is not None:
            pa = pa + self.mixer(torch.cat([oa[:, 1:], db[:, 1:]], 1)).squeeze(1)
            pb = pb + self.mixer(torch.cat([ob[:, 1:], da[:, 1:]], 1)).squeeze(1)
        if not with_box:
            return pa, pb
        return pa, pb, *self._box((oa, da), (ob, db), site)


def _nll(err, log_s):
    return 0.5 * (err / log_s.exp()) ** 2 + log_s


@dataclass
class Scaler:
    mean: np.ndarray
    sd: np.ndarray

    def __call__(self, x):
        """Standardized, missing -> 0, plus a missing flag per rank column."""
        z = (x - self.mean) / self.sd
        nan = np.isnan(x)
        return np.concatenate([np.where(nan, 0.0, z), nan[:, self.flag]], 1).astype(np.float32)

    @property
    def flag(self):
        return [i for i, c in enumerate(feature_names()) if c.startswith("rank_")]


def fit_scaler(x) -> Scaler:
    return Scaler(np.nanmean(x, 0), np.nanstd(x, 0) + 1e-6)


def game_arrays(games: pd.DataFrame, ratings: pd.DataFrame) -> dict:
    """Both teams' ratings going into each game, row-aligned with games."""
    cols = feature_names()
    key = pd.MultiIndex.from_frame(ratings[["Season", "DayNum", "TeamID"]])
    vals = ratings[cols].to_numpy(float)

    def take(team_col):
        at = key.get_indexer(pd.MultiIndex.from_arrays([games.Season, games.DayNum, games[team_col]]))
        if (at < 0).any():
            raise ValueError(f"{(at < 0).sum()} games have no ratings for {team_col}")
        return vals[at]

    w, l = take("WTeamID"), take("LTeamID")
    wbox, lbox = box_scores(games)
    return {"w": w, "l": l, "wbox": wbox, "lbox": lbox, "site": games.site.to_numpy(float),
            "ws": games.WScore.to_numpy(float), "ls": games.LScore.to_numpy(float),
            "line": games.line.to_numpy(float), "season": games.Season.to_numpy(),
            "day": games.DayNum.to_numpy()}


class FittedOD:
    def __init__(self, nets, scaler, device):
        self.nets, self.scaler, self.device = nets, scaler, device

    def _t(self, x):
        return torch.tensor(x, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def margin(self, xa, xb, site=None):
        """(expected margin, P(a wins)), averaged over seeds."""
        a, b = self._t(self.scaler(xa)), self._t(self.scaler(xb))
        s = self._t(np.zeros(len(xa)) if site is None else site)
        ms, ps = [], []
        for net in self.nets:
            pa, pb = net(a, b, s)
            ms.append((pa - pb).cpu().numpy())
            ps.append(torch.special.ndtr((pa - pb) / net.log_s_margin.exp()).cpu().numpy())
        return np.mean(ms, 0).astype(float), np.mean(ps, 0).astype(float)

    @torch.no_grad()
    def strengths(self, x):
        """Per-team (offense, defense) scalars, averaged over seeds. Defense is
        points added to the opponent: lower is better."""
        t = self._t(self.scaler(x))
        outs = [net.team(t) for net in self.nets]
        return (np.mean([o[:, 0].cpu().numpy() for o, _ in outs], 0),
                np.mean([d[:, 0].cpu().numpy() for _, d in outs], 0))


def fit_od(arr: dict, mask, seeds, cfg: ODConfig = ODConfig(), device=None, weight=None,
           on_epoch=None) -> FittedOD:
    """Train one net per seed on arr's games where mask. on_epoch(epoch,
    FittedOD of the single net) is called each epoch (diagnostics only)."""
    dev = device or default_device()
    idx = np.flatnonzero(mask)
    scaler = fit_scaler(np.concatenate([arr["w"][idx], arr["l"][idx]]))
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
    w, l = t(scaler(arr["w"][idx])), t(scaler(arr["l"][idx]))
    site, ws, ls = t(arr["site"][idx]), t(arr["ws"][idx]), t(arr["ls"][idx])
    line = t(np.nan_to_num(arr["line"][idx]))
    has = t(~np.isnan(arr["line"][idx]))
    if cfg.box_weight:
        both = np.concatenate([arr["wbox"][idx], arr["lbox"][idx]])
        box_mean, box_sd = both.mean(0), both.std(0)
        wbox, lbox = (t((arr[k][idx] - box_mean) / box_sd) for k in ("wbox", "lbox"))
    gw = t(np.ones(len(idx)) if weight is None else weight[idx])
    nets = []
    for seed in seeds:
        torch.manual_seed(seed)
        net = ODNet(w.shape[1], cfg).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        steps = cfg.epochs * -(-len(idx) // cfg.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr * 2, total_steps=steps)
        for ep in range(1, cfg.epochs + 1):
            net.train()
            for b in torch.randperm(len(idx), device=dev).split(cfg.batch):
                pa, pb, *box = net(w[b], l[b], site[b], with_box=bool(cfg.box_weight))
                m = pa - pb
                loss = cfg.score_weight * (_nll(ws[b] - ls[b] - m, net.log_s_margin)
                                           + _nll(ws[b] + ls[b] - pa - pb, net.log_s_total))
                loss = loss + cfg.line_weight * has[b] * _nll(line[b] - m, net.log_s_line)
                if box:
                    loss = loss + cfg.box_weight * (_nll(wbox[b] - box[0], net.log_s_box)
                                                    + _nll(lbox[b] - box[1], net.log_s_box)).mean(1)
                loss = (gw[b] * loss).sum() / gw[b].sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
            if on_epoch is not None:
                net.eval()
                on_epoch(ep, FittedOD([net], scaler, dev))
        net.eval()
        nets.append(net)
    return FittedOD(nets, scaler, dev)


def tourney_view(ratings: pd.DataFrame) -> pd.DataFrame:
    """Ratings through Selection Sunday, indexed by (Season, TeamID)."""
    return ratings[ratings.DayNum == TOURNEY_VIEW_DAY].set_index(["Season", "TeamID"])[feature_names()]


def load_training_data(through: int | None = None) -> tuple[dict, pd.DataFrame]:
    """(game_arrays, tourney_view) over regular seasons, up to `through`."""
    games = load_games()
    if games["DayNum"].max() > LAST_REGULAR_DAY:
        raise ValueError("games after Selection Sunday in the regular-season table")
    if through is not None:
        games = games[games["Season"] <= through].reset_index(drop=True)
    ratings = build(games)
    return game_arrays(games, ratings), tourney_view(ratings)


def od_pairs(fitted: FittedOD, view: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Neutral-site p(team_a beats team_b) for pairs (season, team_a, team_b)."""
    side = lambda c: view.loc[list(zip(pairs["season"], pairs[c]))].to_numpy(float)
    _, p = fitted.margin(side("team_a"), side("team_b"))
    return pairs[["season", "team_a", "team_b"]].assign(p_a_wins=p)


class PretrainedMember:
    """A stage-1 model whose fit() does nothing: its network is already
    trained and its probabilities computed. predict_proba needs X indexed by
    (season, team_a, team_b), as src.models.loso builds it.

    pairs: od_pairs output with team_a < team_b. last_season: the latest
    season the network trained on."""

    def __init__(self, pairs: pd.DataFrame, last_season: int):
        if not (pairs["team_a"] < pairs["team_b"]).all():
            raise ValueError("pairs must have team_a < team_b")
        self.p = pairs.set_index(["season", "team_a", "team_b"])["p_a_wins"]
        self.last_season = int(last_season)

    def fit(self, rows, holdout):
        # LOSO rows run to the last season; a forecast's stop at its target.
        if self.last_season > rows.season.max():
            raise ValueError(f"the pretrained network saw season {self.last_season}, but the "
                             f"training rows for {holdout} stop at {rows.season.max()}")
        return self

    def predict_proba(self, X) -> np.ndarray:
        if X.index.nlevels != 3:
            raise ValueError("X must be indexed by (season, team_a, team_b)")
        season, a, b = (X.index.get_level_values(i).to_numpy() for i in range(3))
        at = self.p.index.get_indexer(pd.MultiIndex.from_arrays(
            [season, np.minimum(a, b), np.maximum(a, b)]))
        if (at < 0).any():
            raise ValueError(f"{(at < 0).sum()} matchups outside the pretrained pairs")
        low = self.p.to_numpy()[at]
        p = np.where(a < b, low, 1 - low)
        return np.column_stack([1 - p, p])


def pretrained_member(feature_matrix: pd.DataFrame, seeds, through: int | None = None,
                      cfg: ODConfig = CONFIG) -> PretrainedMember:
    """Train the network and predict every pair of teams in each season of
    feature_matrix. through: the last season it may see (a forecast's
    target); None, for LOSO, is the last one in feature_matrix, so a season
    whose field is not set yet stays out, as it does for the other members."""
    if through is None:
        through = int(feature_matrix["Season"].max())
    arr, view = load_training_data(through)
    fitted = fit_od(arr, np.ones(len(arr["season"]), bool), seeds, cfg)
    last = int(arr["season"].max())
    pairs = [(int(s), a, b) for s, g in feature_matrix.groupby("Season") if s <= last
             for a, b in combinations(sorted(g["TeamID"].astype(int).unique()), 2)]
    return PretrainedMember(od_pairs(fitted, view, pd.DataFrame(
        pairs, columns=["season", "team_a", "team_b"])), last)
