"""Verify the lab reproduces production LOSO (XGB with committed per-season params)."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiments.lab import Lab, metrics
from src.features.stage1 import build_stage1_features
from src.models.matchup import expand_feature_cols
from src.models.stage1 import Stage1XGB, load_params_by_season

CACHE = Path("C:/Users/Alden/AppData/Local/Temp/claude/s/814639538761/scratchpad") / "lab.pkl"  # scratch cache


def get_lab():
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    lab = Lab.build(build_stage1_features(verbose=False))
    pickle.dump(lab, open(CACHE, "wb"))
    return lab


if __name__ == "__main__":
    lab = get_lab()
    print("rows", lab.rows["X"].shape, "tourney rows", lab.rows["is_tourney"].sum(), "margin nan", np.isnan(lab.rows["margin"]).sum())
    params = load_params_by_season(open("output/v4_loso_params_by_season.json").read())
    cols = expand_feature_cols(lab.fs.feature_cols)
    holdouts = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else None

    def xgb(tr, Xte, holdout, **_):
        m = Stage1XGB(params_by_season=params)
        fit = m.fit(pd.DataFrame(tr.X, columns=cols), pd.Series(tr.y), tr.w, tr.season, holdout)
        return fit.predict_proba(pd.DataFrame(Xte, columns=cols))[:, 1]

    pw = lab.run(xgb, holdouts=holdouts, verbose=False)
    ref = pd.read_csv("output/pairwise_v4.csv")
    m = pw.merge(ref, on=["season", "team_a", "team_b"], suffixes=("", "_ref"))
    print("pairs", len(pw), "matched", len(m), "max |dp|", float((m.p_a_wins - m.p_a_wins_ref).abs().max()))
