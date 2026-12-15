"""Per-season regular-season rating model with low-rank style interactions.

margin(i vs j) = h * loc + (o_i - d_j) - (o_j - d_i) + u_i.v_j - u_j.v_i

Fit by weighted least squares (ridge) on one season's regular-season games
only -- all before that season's tournament, so the model is legal for any
season including a LOSO holdout. The interaction term is antisymmetric, so
pred(i, j) = -pred(j, i).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.config import data_path

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_regular():
    df = pd.read_csv(data_path("mania_dir") / "MRegularSeasonCompactResults.csv")
    return df


def fit_season(games: pd.DataFrame, rank: int = 4, l2_base: float = 1e-3, l2_int: float = 1e-1,
               steps: int = 1500, seed: int = 0, time_decay: float = 0.0):
    teams = np.unique(np.r_[games.WTeamID, games.LTeamID])
    ix = {t: k for k, t in enumerate(teams)}
    w_i = torch.tensor(games.WTeamID.map(ix).to_numpy(), device=DEV)
    l_i = torch.tensor(games.LTeamID.map(ix).to_numpy(), device=DEV)
    loc = torch.tensor(games.WLoc.map({"H": 1.0, "A": -1.0, "N": 0.0}).to_numpy(), device=DEV, dtype=torch.float32)
    y = torch.tensor((games.WScore - games.LScore).clip(upper=30).to_numpy(), device=DEV, dtype=torch.float32)
    day = games.DayNum.to_numpy()
    wt = torch.tensor(np.exp(-time_decay * (day.max() - day) / 30.0), device=DEV, dtype=torch.float32)
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = len(teams)
    o = torch.zeros(n, device=DEV, requires_grad=True)
    d = torch.zeros(n, device=DEV, requires_grad=True)
    U = (0.01 * torch.randn(n, rank, generator=g)).to(DEV).requires_grad_(True)
    V = (0.01 * torch.randn(n, rank, generator=g)).to(DEV).requires_grad_(True)
    h = torch.zeros(1, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([o, d, U, V, h], lr=0.05)

    def pred(i, j, lc):
        inter = (U[i] * V[j]).sum(-1) - (U[j] * V[i]).sum(-1) if rank else 0.0
        return h * lc + (o[i] - d[j]) - (o[j] - d[i]) + inter

    for _ in range(steps):
        r = pred(w_i, l_i, loc) - y
        loss = (wt * r ** 2).sum() / wt.sum() + l2_base * (o.pow(2).mean() + d.pow(2).mean()) \
            + l2_int * (U.pow(2).sum(-1).mean() + V.pow(2).sum(-1).mean())
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return {"ix": ix, "o": o.cpu().numpy(), "d": d.cpu().numpy(), "U": U.cpu().numpy(),
                "V": V.cpu().numpy(), "h": float(h)}


def predict(model, a, b):
    """Neutral-site predicted margin of a over b (NaN for unknown teams)."""
    ix = model["ix"]
    out = np.full(len(a), np.nan)
    for k, (x, y) in enumerate(zip(a, b)):
        i, j = ix.get(int(x)), ix.get(int(y))
        if i is None or j is None:
            continue
        o, d, U, V = model["o"], model["d"], model["U"], model["V"]
        out[k] = (o[i] - d[j]) - (o[j] - d[i]) + U[i] @ V[j] - U[j] @ V[i]
    return out
