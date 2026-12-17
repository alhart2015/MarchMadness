"""The game-sequence network, a member of the blend since v7 (#69, idea 4).

Each team is read from its earlier games that season, in order: box scores of
both sides, result, site, closing line, days ago, and the opponent's ratings
as of the day being predicted. A transformer turns them into a vector that
feeds the same offense and defense towers as src.models.pretrain, beside the
team's own as-of-date ratings (ratings=True) or instead of them (False: only
last season's ratings, rest and games played remain). Since v8 it also gets
the team's roster features and, per past game, how that game's lineup
compares with the current rotation (src.features.roster).

A history holds only games from days strictly before the predicted one.
pretrained_members() trains this network and src.models.pretrain's for
production: regular-season games only, so one pair serves every LOSO holdout.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.features import roster
from src.features.asof import STATS, TOURNEY_VIEW_DAY, _sides, feature_names
from src.models.mlp import default_device
from src.models.pretrain import (CONFIG, ODConfig, ODNet, PretrainedMember, _nll, field_pairs, fit_od,
                                 fit_scaler, game_arrays, game_weights, hide_rosters, input_names, load_training_games, od_pairs,
                                 score_loss, some_rows, tourney_view)

MAX_HISTORY = 40
KEEP = ["prior_off", "prior_def", "rest", "games"]  # own inputs when ratings=False


@dataclass(frozen=True)
class SeqConfig(ODConfig):
    hidden: int = 512
    epochs: int = 15
    ratings: bool = True
    width: int = 64
    layers: int = 2
    heads: int = 4
    order: bool = True       # False: hide when each game was played
    game_dropout: float = 0.1  # share of past games hidden in training
    roster_dropout: float = 0.0  # share of teams whose rosters and lineups are hidden in training


# Production: "games only" of docs/notes/2026-12-16-sequence-model.md, with
# rosters (docs/notes/2026-12-16-player-rosters.md). Rosters are hidden in some
# training games so that seasons without player data (2003-2005) stay familiar.
V8_SEQ_CONFIG = SeqConfig(epochs=20, ratings=False, roster_dropout=0.25)
V9_SEQ_CONFIG = replace(V8_SEQ_CONFIG, spread="win")  # withdrawn: docs/notes/2026-12-17-past-only-gate.md
SEQ_CONFIG = V8_SEQ_CONFIG


def side_tokens(g: pd.DataFrame) -> np.ndarray:
    """One row per team-game: the winners' sides, then the losers'."""
    s = _sides(g)
    stats = np.stack([s[k] for k in STATS], -1)
    margin = (g["WScore"] - g["LScore"]).to_numpy(float)
    total = (g["WScore"] + g["LScore"]).to_numpy(float)
    line, site = g["line"].to_numpy(float), g["site"].to_numpy(float)
    has = ~np.isnan(line)
    line = np.nan_to_num(line)

    def side(c, sgn):
        return np.column_stack([stats[:, c], stats[:, 1 - c], s["_poss"], total, g["NumOT"], has,
                                sgn * margin, sgn * site, sgn * line])
    return np.concatenate([side(0, 1), side(1, -1)])


def all_sides(g: pd.DataFrame) -> pd.DataFrame:
    """Every (Season, DayNum, TeamID) to predict from: the winners of g, its
    losers, then each team-season on Selection Sunday."""
    side = pd.DataFrame({"Season": np.tile(g["Season"], 2), "DayNum": np.tile(g["DayNum"], 2),
                         "TeamID": np.r_[g["WTeamID"], g["LTeamID"]]})
    view = side[["Season", "TeamID"]].drop_duplicates().assign(DayNum=TOURNEY_VIEW_DAY)
    return pd.concat([side, view], ignore_index=True)


def histories(g: pd.DataFrame) -> np.ndarray:
    """(len(all_sides(g)), MAX_HISTORY) rows of side_tokens: the team's games
    on days strictly before each side's, most recent first, then -1."""
    side, n_played = all_sides(g), 2 * len(g)
    out = np.full((len(side), MAX_HISTORY), -1, dtype=np.int64)
    for _, t in side.groupby(["Season", "TeamID"]):
        t = t.sort_values("DayNum", kind="stable")
        rows, day = t.index.to_numpy(), t["DayNum"].to_numpy()
        for r, before in zip(rows, np.searchsorted(day, day, side="left")):
            past = rows[:before][::-1][:MAX_HISTORY]
            out[r, :len(past)] = past
    if out.max() >= n_played:
        raise ValueError("a history holds something other than a played game")
    return out


def sequence_arrays(games: pd.DataFrame, ratings: pd.DataFrame, players: pd.DataFrame | None = None) -> dict:
    """game_arrays plus, for each of all_sides(games), the history and the row
    in `table` of every team's ratings that day. "view" gives the side of each
    (Season, TeamID) on Selection Sunday. players adds "lineup", how each past
    game's lineup compares with the current rotation (src.features.roster)."""
    arr = game_arrays(games, ratings)
    ratings = ratings.reset_index(drop=True)
    side = all_sides(games)
    opp = np.r_[games["LTeamID"], games["WTeamID"]]
    key = pd.MultiIndex.from_frame(ratings[["Season", "DayNum", "TeamID"]])
    hist = histories(games)
    # Past opponents' ratings on the predicted day sit in the same (season,
    # day) block as the team's own, at the opponent's fixed place in it.
    place = ratings.groupby(["Season", "DayNum"]).cumcount().to_numpy()
    own = key.get_indexer(pd.MultiIndex.from_frame(side))
    played = side.iloc[:len(opp)]
    opp_place = place[key.get_indexer(pd.MultiIndex.from_frame(played.assign(TeamID=opp)))]
    opp_row = np.where(hist >= 0, (own - place[own])[:, None] + opp_place[hist], 0)
    known = hist >= 0
    table_team = ratings["TeamID"].to_numpy()
    if not (table_team[opp_row[known]] == opp[hist[known]]).all():
        raise ValueError("ratings blocks do not list the same teams in the same order")
    if players is not None:
        arr["lineup"] = roster.lineups(players, side, hist)
    return {**arr, "table": ratings[input_names(ratings)].to_numpy(float), "own": own, "hist": hist,
            "opp_row": opp_row, "tokens": side_tokens(games), "side_day": side["DayNum"].to_numpy(),
            "view": side.iloc[len(opp):].reset_index().set_index(["Season", "TeamID"])["index"]}


class SeqNet(ODNet):
    """ODNet whose towers read (own inputs, encoded history).

    Only the encoder, and only in training, runs in bfloat16 (for speed).
    Scores must not: bfloat16 values near 70 are 0.5 points apart."""

    def __init__(self, d_own, d_token, cfg: SeqConfig, amp: bool = False):
        super().__init__(d_own + cfg.width, cfg)
        self.amp = amp
        w = cfg.width
        self.embed = nn.Sequential(nn.Linear(d_token, 2 * w), nn.GELU(), nn.Linear(2 * w, w))
        self.query = nn.Linear(d_own, w)
        layer = nn.TransformerEncoderLayer(w, cfg.heads, 4 * w, cfg.dropout, "gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(w)

    def team(self, x):
        own, tokens, hidden = x
        with torch.autocast(own.device.type, torch.bfloat16, enabled=self.amp and self.training):
            seq = torch.cat([self.query(own)[:, None], self.embed(tokens)], 1)
            mask = torch.cat([torch.zeros_like(hidden[:, :1]), hidden], 1)
            h = self.encoder(seq, src_key_padding_mask=mask)[:, 0]
        return super().team(torch.cat([own, self.norm(h.float())], 1))


class Inputs:
    """Network inputs for sides of arr, scaled on the training games."""

    def __init__(self, arr, idx, cfg: SeqConfig, dev):
        n = len(arr["season"])
        sides = np.r_[idx, idx + n]
        self.scaler = scaler = fit_scaler(np.concatenate([arr["w"][idx], arr["l"][idx]]))
        t = lambda a: torch.tensor(a, device=dev)
        self.cfg = cfg
        self.table = t(scaler(arr["table"]))
        tok = arr["tokens"]
        mean, sd = tok[sides].mean(0), tok[sides].std(0) + 1e-6
        mean[-3:] = 0  # signed columns: zero stays zero
        self.tokens = t(((tok - mean) / sd).astype(np.float32))
        self.own, self.hist, self.opp_row = t(arr["own"]), t(arr["hist"]), t(arr["opp_row"])
        self.lineup = None
        if "lineup" in arr:
            x = arr["lineup"]
            known = x[sides][x[sides][..., 0] > 0]
            mean, sd = np.zeros(x.shape[2]), np.ones(x.shape[2])
            if len(known):  # none when training stops before the player data starts
                mean[1:], sd[1:] = known[:, 1:].mean(0), known[:, 1:].std(0) + 1e-6
            self.lineup = t(((x - mean) / sd * x[..., :1]).astype(np.float32))
        self.day = t(arr["side_day"].astype(np.float32))
        # Columns of the table: ratings, rosters if any, then missing flags.
        n_rate, n_in, d = len(feature_names()), arr["table"].shape[1], self.table.shape[1]
        rosters = list(range(n_rate, n_in))
        self.has_roster = bool(rosters)
        self.keep = None if cfg.ratings else [feature_names().index(c) for c in KEEP] + rosters
        # Past opponents are described by their ratings alone.
        self.opp = [i for i in range(d) if i not in rosters]

    @property
    def dims(self):
        d = self.table.shape[1]
        return (d if self.keep is None else len(self.keep)), self.tokens.shape[1] + len(self.opp) + 3 + (
            0 if self.lineup is None else self.lineup.shape[2])

    def __call__(self, side, training=False):
        hist = self.hist[side]
        width = max(1, int((hist >= 0).sum(1).max()))
        hist = hist[:, :width]
        hidden = hist < 0
        at = hist.clamp(min=0)
        ago = (self.day[side][:, None] - self.day[at]) * ~hidden
        when = torch.stack([ago / 60, torch.exp(-ago / 14),
                            torch.arange(width, device=ago.device).expand_as(ago) / 30], -1)
        if not self.cfg.order:
            when = torch.zeros_like(when)
        own = self.table[self.own[side]]
        no_roster = None
        if training and self.cfg.roster_dropout and self.has_roster:
            no_roster = some_rows(own, self.cfg.roster_dropout)
            own = hide_rosters(own, self.scaler, no_roster)
        tokens = [self.tokens[at], self.table[self.opp_row[side][:, :width]][..., self.opp], when]
        if self.lineup is not None:
            lineup = self.lineup[side][:, :width]
            tokens.append(lineup if no_roster is None else lineup * ~no_roster[..., None])
        tokens = torch.cat(tokens, -1)
        if training and self.cfg.game_dropout:
            hidden = hidden | (torch.rand(hidden.shape, device=hidden.device) < self.cfg.game_dropout)
        return (own if self.keep is None else own[:, self.keep]), tokens, hidden


class FittedSeq:
    def __init__(self, nets, inputs, n, device):
        self.nets, self.inputs, self.n, self.device = nets, inputs, n, device

    @torch.no_grad()
    def side_prob(self, a, b, site):
        """P(side a beats side b), averaged over seeds."""
        out = []
        for part in np.array_split(np.arange(len(a)), max(1, len(a) // 4096)):
            s = torch.tensor(site[part], dtype=torch.float32, device=self.device)
            a_in, b_in = (self.inputs(torch.tensor(x[part], device=self.device)) for x in (a, b))
            ps = []
            for net in self.nets:
                pa, pb, log_s = net.outcome(a_in, b_in, s)
                ps.append(torch.special.ndtr((pa - pb) / log_s.exp()))
            out.append(torch.stack(ps).mean(0).cpu().numpy())
        return np.concatenate(out).astype(float)

    def win_prob(self, games, site):
        """P(winner's side wins) for rows of games."""
        games = np.asarray(games)
        return self.side_prob(games, games + self.n, site[games])

    def pairs(self, arr, pairs: pd.DataFrame) -> pd.DataFrame:
        """Neutral-site p(team_a beats team_b) on Selection Sunday."""
        a, b = (arr["view"].loc[list(zip(pairs["season"], pairs[c]))].to_numpy() for c in ("team_a", "team_b"))
        return pairs[["season", "team_a", "team_b"]].assign(p_a_wins=self.side_prob(a, b, np.zeros(len(a))))


def fit_sequence(arr: dict, mask, seeds, cfg: SeqConfig = SeqConfig(), device=None, on_epoch=None) -> FittedSeq:
    """fit_od for sequence_arrays: same targets, losses and schedule."""
    dev = str(device or default_device())
    idx, n = np.flatnonzero(mask), len(arr["season"])
    inputs = Inputs(arr, idx, cfg, dev)
    f = lambda k: torch.tensor(np.nan_to_num(arr[k][idx]), dtype=torch.float32, device=dev)
    rows, site, ws, ls, line = torch.tensor(idx, device=dev), f("site"), f("ws"), f("ls"), f("line")
    has = torch.tensor(~np.isnan(arr["line"][idx]), dtype=torch.float32, device=dev)
    gw = game_weights(arr, idx, cfg)
    gw = None if (gw == 1).all() else torch.tensor(gw, dtype=torch.float32, device=dev)
    nets = []
    for seed in seeds:
        torch.manual_seed(seed)
        net = SeqNet(*inputs.dims, cfg, amp=dev.startswith("cuda")).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, cfg.lr * 2, total_steps=cfg.epochs * -(-len(idx) // cfg.batch))
        for ep in range(1, cfg.epochs + 1):
            net.train()
            for b in torch.randperm(len(idx), device=dev).split(cfg.batch):
                pa, pb, log_s = net.outcome(inputs(rows[b], True), inputs(rows[b] + n, True), site[b])
                m = pa - pb
                loss = score_loss(net, cfg, m, pa, pb, log_s, ws[b], ls[b])
                loss = loss + cfg.line_weight * has[b] * _nll(line[b] - m, net.log_s_line)
                loss = loss.mean() if gw is None else (gw[b] * loss).sum() / gw[b].sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                sched.step()
            if on_epoch is not None:
                net.eval()
                on_epoch(ep, FittedSeq([net], inputs, n, dev))
        net.eval()
        nets.append(net)
    return FittedSeq(nets, inputs, n, dev)


def pretrained_members(feature_matrix: pd.DataFrame, seeds, through: int | None = None,
                       cfg: ODConfig = CONFIG, seq_cfg: SeqConfig = SEQ_CONFIG
                       ) -> tuple[PretrainedMember, PretrainedMember]:
    """Train (the offense/defense network, the game-sequence network) and
    predict every pair of teams in each season of feature_matrix. through:
    the last season they may see (a forecast's target); None, for LOSO, is
    the last one in feature_matrix, so a season whose field is not set yet
    stays out, as it does for the other members."""
    if through is None:
        through = int(feature_matrix["Season"].max())
    games, ratings, players = load_training_games(through)
    arr = sequence_arrays(games, ratings, players)
    every, last = np.ones(len(games), bool), int(games["Season"].max())
    pairs = field_pairs(feature_matrix, last)
    od = od_pairs(fit_od(arr, every, seeds, cfg), tourney_view(ratings), pairs)
    seq = fit_sequence(arr, every, seeds, seq_cfg).pairs(arr, pairs)
    return PretrainedMember(od, last), PretrainedMember(seq, last)
