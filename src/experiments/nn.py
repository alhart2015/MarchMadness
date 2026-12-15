"""Antisymmetric MLP for the lab: logit(x) = g(x) - g(-x), so
P(A beats B) = 1 - P(B beats A) exactly. Epoch count is chosen inside each
LOSO fold by early stopping on held-out training seasons, then the net is
refit on all training rows for that many epochs; nothing sees the holdout.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class MLPConfig:
    hidden: tuple = (64, 32)
    dropout: float = 0.3
    weight_decay: float = 1e-2
    lr: float = 3e-4
    max_epochs: int = 3000
    patience: int = 200
    val_seasons: int = 4
    seeds: tuple = (42, 43, 44, 45, 46)
    target: str = "bce"          # "bce" on wins, or "margin" (Gaussian on point margin)
    input_noise: float = 0.0


class G(nn.Module):
    def __init__(self, d, hidden, dropout):
        super().__init__()
        layers, prev = [], d
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return (self.net(x) - self.net(-x)).squeeze(-1)


def _loss(cfg, out, y, margin, w, log_sigma):
    if cfg.target == "margin":
        sigma = log_sigma.exp()
        nll = 0.5 * ((margin - out) / sigma) ** 2 + log_sigma
        return (w * nll).sum() / w.sum()
    return (w * nn.functional.binary_cross_entropy_with_logits(out, y, reduction="none")).sum() / w.sum()


def _to_prob(cfg, out, log_sigma):
    if cfg.target == "margin":
        return torch.special.ndtr(out / log_sigma.exp())
    return torch.sigmoid(out)


def _train(cfg, X, y, m, w, seed, epochs, Xval=None, yval=None, wval=None):
    torch.manual_seed(seed)
    net = G(X.shape[1], cfg.hidden, cfg.dropout).to(DEV)
    log_sigma = nn.Parameter(torch.tensor(np.log(11.0), device=DEV))
    params = list(net.parameters()) + ([log_sigma] if cfg.target == "margin" else [])
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    best, best_ep, since = np.inf, 0, 0
    for ep in range(1, epochs + 1):
        net.train()
        xin = X + cfg.input_noise * torch.randn_like(X) if cfg.input_noise else X
        loss = _loss(cfg, net(xin), y, m, w, log_sigma)
        opt.zero_grad(); loss.backward(); opt.step()
        if Xval is not None:
            net.eval()
            with torch.no_grad():
                p = _to_prob(cfg, net(Xval), log_sigma).clamp(1e-6, 1 - 1e-6)
                vl = float(-(wval * (yval * p.log() + (1 - yval) * (1 - p).log())).sum() / wval.sum())
            if vl < best - 1e-5:
                best, best_ep, since = vl, ep, 0
            else:
                since += 1
                if since > cfg.patience:
                    break
    net.eval()
    return net, log_sigma, best_ep


def make_fit_predict(cfg: MLPConfig, log=None):
    def fit_predict(tr, Xte, holdout, **_):
        mu, sd = tr.X.mean(0), tr.X.std(0) + 1e-9
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=DEV)
        X, Xt = t((tr.X - mu) / sd), t((Xte - mu) / sd)
        y, m, w = t(tr.y), t(tr.margin), t(tr.w)
        seasons = np.unique(tr.season)
        preds, eps = [], []
        for seed in cfg.seeds:
            rng = np.random.default_rng(seed + 1000 * int(holdout))
            val = rng.choice(seasons, cfg.val_seasons, replace=False)
            vmask = np.isin(tr.season, val)
            vt = vmask & tr.is_tourney  # validate on tournament rows only
            tm = torch.tensor(~vmask, device=DEV); vm = torch.tensor(vt, device=DEV)
            _, _, best_ep = _train(cfg, X[tm], y[tm], m[tm], w[tm], seed, cfg.max_epochs, X[vm], y[vm], w[vm])
            net, ls, _ = _train(cfg, X, y, m, w, seed, max(best_ep, 10))
            with torch.no_grad():
                preds.append(_to_prob(cfg, net(Xt), ls).cpu().numpy())
            eps.append(best_ep)
        if log is not None:
            log.append((holdout, eps))
        return np.mean(preds, axis=0)
    return fit_predict
