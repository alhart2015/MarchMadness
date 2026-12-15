"""MarginMLP: the neural half of the production stage-1 blend.

An MLP g over the matchup diffs, made exactly antisymmetric,
f(x) = g(x) - g(-x), so P(A beats B) = 1 - P(B beats A). It is trained on
point margin -- a Gaussian NLL, margin ~ N(f(x), sigma^2) with sigma
learned -- and predicts P(win) = Phi(f(x) / sigma).

Inside each fit, the epoch count is chosen by early stopping on the
tournament rows of `val_seasons` random seasons that have tournament
games (tournament log loss); the net is then refit on all rows for that many epochs. Nothing
outside `rows` is seen. One net per seed; probabilities are averaged.

Training is full-batch AdamW on the GPU when CUDA is available (results
then match only on the same hardware and torch build), else the CPU.
Findings: docs/notes/2026-12-15-nn-loop.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class MLPConfig:
    hidden: tuple = (64, 32)
    dropout: float = 0.3
    weight_decay: float = 1e-2
    lr: float = 3e-4
    max_epochs: int = 3000
    patience: int = 200
    min_epochs: int = 10
    val_seasons: int = 4
    init_sigma: float = 11.0   # points; a typical game's margin spread


class AntisymmetricNet(nn.Module):
    def __init__(self, d: int, hidden, dropout: float):
        super().__init__()
        layers, prev = [], d
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return (self.net(x) - self.net(-x)).squeeze(-1)


def _win_prob(out, log_sigma):
    return torch.special.ndtr(out / log_sigma.exp())


def _train(cfg: MLPConfig, X, m, w, seed: int, epochs: int, device, val=None):
    """Full-batch training for up to `epochs`. With val = (X, y, w), stop
    after `patience` epochs without a better val log loss. Returns
    (net, log_sigma, best epoch)."""
    torch.manual_seed(seed)
    net = AntisymmetricNet(X.shape[1], cfg.hidden, cfg.dropout).to(device)
    log_sigma = nn.Parameter(torch.tensor(np.log(cfg.init_sigma), device=device))
    opt = torch.optim.AdamW(list(net.parameters()) + [log_sigma], lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    best, best_ep, since = np.inf, 0, 0
    for ep in range(1, epochs + 1):
        net.train()
        sigma = log_sigma.exp()
        nll = 0.5 * ((m - net(X)) / sigma) ** 2 + log_sigma
        loss = (w * nll).sum() / w.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if val is not None:
            Xv, yv, wv = val
            net.eval()
            with torch.no_grad():
                p = _win_prob(net(Xv), log_sigma).clamp(1e-6, 1 - 1e-6)
                vl = float(-(wv * (yv * p.log() + (1 - yv) * (1 - p).log())).sum() / wv.sum())
            if vl < best - 1e-5:
                best, best_ep, since = vl, ep, 0
            else:
                since += 1
                if since > cfg.patience:
                    break
    net.eval()
    return net, log_sigma, best_ep


class FittedMLP:
    def __init__(self, nets, mu, sd, columns, device):
        self.nets = nets          # [(net, log_sigma)]
        self.mu, self.sd = mu, sd
        self.columns = list(columns)
        self.device = device
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X) -> np.ndarray:
        x = (X[self.columns].to_numpy(float) - self.mu) / self.sd
        xt = torch.tensor(x, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            p = np.mean([_win_prob(net(xt), ls).cpu().numpy() for net, ls in self.nets], axis=0)
        p = p.astype(float)
        return np.column_stack([1 - p, p])


class MarginMLP:
    """Model interface of src/models/stage1.py. best_epochs_[holdout] lists
    the early-stopping epoch per seed (diagnostic)."""

    def __init__(self, seeds, config: MLPConfig = MLPConfig(), device=None):
        self.seeds = list(seeds)
        self.config = config
        self.device = device
        self.best_epochs_: dict = {}

    def fit(self, rows, holdout):
        cfg = self.config
        dev = self.device or default_device()
        Xn = rows.X.to_numpy(float)
        mu, sd = Xn.mean(0), Xn.std(0) + 1e-9
        t = lambda a: torch.tensor(np.asarray(a, dtype=float), dtype=torch.float32, device=dev)
        X, y, m, w = t((Xn - mu) / sd), t(rows.y), t(rows.margin), t(rows.weight)
        # Validation draws only seasons with tournament games (the
        # target's regular season and unplayed tournaments have none).
        tourney_seasons = np.unique(rows.season[rows.is_tourney])
        n_val = min(cfg.val_seasons, len(tourney_seasons) - 1)
        if n_val < 1:
            raise ValueError("MarginMLP needs tournament games from at least two seasons "
                             f"to choose its epoch count; got {len(tourney_seasons)}")
        nets, eps = [], []
        for seed in self.seeds:
            rng = np.random.default_rng(seed + 1000 * int(holdout))
            val = rng.choice(tourney_seasons, n_val, replace=False)
            in_val = np.isin(rows.season, val)
            fit_m = torch.tensor(~in_val, device=dev)
            val_m = torch.tensor(in_val & rows.is_tourney, device=dev)
            _, _, best_ep = _train(cfg, X[fit_m], m[fit_m], w[fit_m], seed, cfg.max_epochs,
                                   dev, val=(X[val_m], y[val_m], w[val_m]))
            net, log_sigma, _ = _train(cfg, X, m, w, seed, max(best_ep, cfg.min_epochs), dev)
            nets.append((net, log_sigma))
            eps.append(best_ep)
        self.best_epochs_[int(holdout)] = eps
        return FittedMLP(nets, mu, sd, rows.X.columns, dev)
