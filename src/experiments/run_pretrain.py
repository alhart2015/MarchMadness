"""Evaluate the pretrained offense/defense network (#69) against v5.

    python -m src.experiments.run_pretrain gate      # held-out regular seasons, every setup in SWEEP
    python -m src.experiments.run_pretrain box       # box-score targets on the same games
    python -m src.experiments.run_pretrain loso      # tournament LOSO, blends, v5 inputs
    python -m src.experiments.run_pretrain forward   # train on seasons <= target only

The setup (CONFIG) was chosen on the gate alone. Findings:
docs/notes/2026-12-15-pretrain-od.md.
"""
from __future__ import annotations

import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.features.asof import feature_names
from src.features.stage1 import build_stage1_features
from src.ingest.raw import load_tourney_results
from src.models.loso import default_n_jobs, run_loso
from src.models.pretrain import CONFIG, ODConfig, fit_od, fit_scaler, load_training_data, od_pairs
from src.models.stage1 import load_params_by_season, v5_model
from src.score_chalk_brackets import score_pairwise_path

SEED_SETS = {"A": [42, 43, 44, 45, 46], "B": [47, 48, 49, 50, 51]}
WEIGHTS = (1 / 3, 1 / 2)  # 1/3 is v6
# The setups compared before CONFIG was fixed.
_MEDIUM = ODConfig(hidden=256, epochs=30)
_LONG = ODConfig(hidden=512, epochs=60, dropout=0.3)
SWEEP = {
    "128 e12 scores, additive": ODConfig(line_weight=0, mix=False),
    "128 e12 scores": ODConfig(line_weight=0),
    "128 e12 scores+line": ODConfig(),
    "256 e30 scores": replace(_MEDIUM, line_weight=0),
    "256 e30 scores+line, additive": replace(_MEDIUM, mix=False),
    "256 e30 scores+line": _MEDIUM,
    "512 e30 scores+line (CONFIG)": CONFIG,
    "512 e60 d.3 scores": replace(_LONG, line_weight=0),
    "512 e60 d.3 scores+line": _LONG,
}
# Box-score targets (#69 idea 3) against CONFIG.
BOX_SWEEP = {
    "box 0.1": replace(CONFIG, box_weight=0.1),
    "box 0.3": replace(CONFIG, box_weight=0.3),
    "box 1.0": replace(CONFIG, box_weight=1.0),
    "box 0.3, emb 64": replace(CONFIG, box_weight=0.3, emb=64),
    "emb 64 alone": replace(CONFIG, emb=64),
    "box 0.3, 60 epochs": replace(CONFIG, box_weight=0.3, epochs=60),
    "60 epochs alone": replace(CONFIG, epochs=60),
}
FORWARD_START = 2013  # ten earlier seasons to train on
PAIR = ["season", "team_a", "team_b"]


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def blend(a: pd.DataFrame, b: pd.DataFrame, w: float) -> pd.DataFrame:
    """Logit average of two pairwise frames, weight w on b."""
    m = a.merge(b, on=PAIR, suffixes=("", "_b"), validate="one_to_one")
    if len(m) != len(a):
        raise ValueError("frames cover different pairs")
    z = (1 - w) * _logit(m["p_a_wins"]) + w * _logit(m["p_a_wins_b"])
    return m[PAIR].assign(p_a_wins=1 / (1 + np.exp(-z)))


def game_losses(pw: pd.DataFrame, results: pd.DataFrame):
    """(season, probability given to the winner) per played game in pw."""
    look = {(s, a, b): p for s, a, b, p in zip(pw.season, pw.team_a, pw.team_b, pw.p_a_wins)}
    out = []
    for s, w, l in zip(results.Season, results.WTeamID, results.LTeamID):
        p = look.get((s, min(w, l), max(w, l)))
        if p is not None:
            out.append((s, p if w < l else 1 - p))
    season, q = map(np.array, zip(*out))
    return season, q


def report(tag, pw, results, base=None):
    season, q = game_losses(pw, results)
    loss = -np.log(q)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "p.csv"
        pw.to_csv(path, index=False)
        pts = score_pairwise_path(path)["total_pts"]
    line = f"{tag:28s} n {len(q)} LL {loss.mean():.4f} acc {(q > .5).mean():.4f} brkt {pts:.0f}"
    if base is not None:
        d = loss - base
        by = pd.Series(d).groupby(season).mean()
        line += (f" | vs v5 {d.mean():+.4f} (se {d.std() / len(d) ** .5:.4f}), "
                 f"better in {(by < 0).sum()}/{len(by)} seasons")
    print(line, flush=True)
    return loss


def compare(v5, od, results):
    base = report("v5", v5, results)
    report("pretrained alone", od, results, base)
    for w in WEIGHTS:
        report(f"v5 + pretrained (w={w:.2f})", blend(v5, od, w), results, base)


def season_folds(season, n_folds=6):
    seasons = np.unique(season)
    return [np.isin(season, seasons[i::n_folds]) for i in range(n_folds)]


def held_out(arr, cfg, seeds, folds) -> np.ndarray:
    """p(the winner wins) for every game, from nets that never saw its season."""
    p = np.zeros(len(arr["season"]))
    for te in folds:
        _, p[te] = fit_od(arr, ~te, seeds, cfg).margin(arr["w"][te], arr["l"][te], arr["site"][te])
    return p


def box(arr):
    """BOX_SWEEP against CONFIG, paired; standard errors across seasons."""
    folds = season_folds(arr["season"])
    late = arr["day"] >= 100
    loss = lambda p: -np.log(np.clip(p, 1e-6, 1))
    for seeds in ((42, 43), (47, 48)):
        base = loss(held_out(arr, CONFIG, seeds, folds))
        print(f"== seeds {seeds}: CONFIG LL {base.mean():.5f}, day >= 100 {base[late].mean():.5f}", flush=True)
        for tag, cfg in BOX_SWEEP.items():
            new = loss(held_out(arr, cfg, seeds, folds))
            by = pd.Series(new - base).groupby(arr["season"]).mean()
            print(f"{tag:20s} LL {new.mean():.5f} | {(new - base).mean():+.5f} "
                  f"(se {by.std() / len(by) ** .5:.5f}), better in {(by < 0).sum()}/{len(by)} seasons | "
                  f"day >= 100 {(new - base)[late].mean():+.5f}", flush=True)


def gate(arr, seeds=(42, 43)):
    """Regular-season games of held-out seasons: each SWEEP setup against a
    linear fit on the same ratings and the closing line."""
    margin, season = arr["ws"] - arr["ls"], arr["season"]
    lined = ~np.isnan(arr["line"])
    folds = season_folds(season)
    ll = lambda p: f"LL {-np.log(np.clip(p, 1e-6, 1)).mean():.4f} acc {(p > .5).mean():.4f}"
    show = lambda tag, p: print(f"{tag:30s} all {ll(p)} | lined {ll(p[lined])}", flush=True)
    line = arr["line"][lined]
    line_p = norm.cdf(line / np.sqrt(np.mean((margin[lined] - line) ** 2)))
    print(f"{'closing line':30s} {lined.sum()} of {len(margin)} games: {ll(line_p)}")
    lin_p = np.zeros(len(margin))
    scaler = fit_scaler(np.r_[arr["w"], arr["l"]])
    k = len(feature_names())
    X = np.column_stack([(scaler(arr["w"]) - scaler(arr["l"]))[:, :k], arr["site"]])
    for te in folds:
        Z, y = np.r_[X[~te], -X[~te]], np.r_[margin[~te], -margin[~te]]
        b = np.linalg.lstsq(Z, y, rcond=None)[0]
        lin_p[te] = norm.cdf(X[te] @ b / (y - Z @ b).std())
    show("linear on ratings", lin_p)
    for tag, cfg in SWEEP.items():
        show(tag, held_out(arr, cfg, seeds, folds))


def loso(arr, view, fs, results, inputs: bool):
    params = load_params_by_season(Path("output/v6_loso_params_by_season.json").read_text())
    every = np.ones(len(arr["season"]), bool)
    fm = fs.feature_matrix
    for name, seeds in SEED_SETS.items():
        print(f"== LOSO, seed set {name}", flush=True)
        run = lambda f: run_loso(f, v5_model(seeds=seeds, params_by_season=params),
                                 verbose=False, n_jobs=default_n_jobs(len(params))).pairwise
        v5 = run(fs)
        # One network serves every holdout: it sees no tournament game at all.
        fitted = fit_od(arr, every, seeds, CONFIG)
        compare(v5, od_pairs(fitted, view, v5), results)
        if inputs:
            off, dfn = fitted.strengths(view.loc[list(zip(fm.Season, fm.TeamID))].to_numpy(float))
            fm2 = fm.assign(od_off=off, od_def=dfn)
            for tag, cols in (("offense", ["od_off"]), ("defense", ["od_def"]), ("both", ["od_off", "od_def"])):
                report(f"v5 with {tag} as input",
                       run(replace(fs, feature_matrix=fm2, feature_cols=[*fs.feature_cols, *cols])), results)


def _v5_forward(args):
    fs, target, seeds = args
    upto = lambda d: d[d["Season"] <= target]
    past = replace(fs, feature_matrix=upto(fs.feature_matrix), tourney=upto(fs.tourney),
                   regular_results=upto(fs.regular_results))
    return run_loso(past, v5_model(seeds=seeds), holdouts=[target], verbose=False).pairwise


def forward(arr, view, fs, results):
    targets = [int(s) for s in sorted(fs.tourney["Season"].unique()) if s >= FORWARD_START]
    for name, seeds in SEED_SETS.items():
        print(f"== forward only, seed set {name}", flush=True)
        with ProcessPoolExecutor(default_n_jobs(len(targets))) as pool:
            v5 = pd.concat(pool.map(_v5_forward, [(fs, t, seeds) for t in targets]), ignore_index=True)
        od = pd.concat([od_pairs(fit_od(arr, arr["season"] <= t, seeds, CONFIG), view, v5[v5.season == t])
                        for t in targets], ignore_index=True)
        compare(v5, od, results)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=["gate", "box", "loso", "forward"])
    p.add_argument("--no-inputs", action="store_true", help="loso: skip the v5-input ablation")
    args = p.parse_args(argv)
    arr, view = load_training_data()
    if args.what in ("gate", "box"):
        {"gate": gate, "box": box}[args.what](arr)
        return 0
    fs, results = build_stage1_features(verbose=False), load_tourney_results()
    if args.what == "loso":
        loso(arr, view, fs, results, inputs=not args.no_inputs)
    else:
        forward(arr, view, fs, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
