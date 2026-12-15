"""Experiment registry: name -> fn(lab, holdouts) -> pairwise frame."""
from src.experiments.nn import MLPConfig, make_fit_predict

REGISTRY = {}


def idea(fn):
    REGISTRY[fn.__name__] = fn
    return fn


@idea
def mlp_base(lab, holdouts):
    log = []
    pw = lab.run(make_fit_predict(MLPConfig(), log), holdouts, verbose=False)
    print("best epochs:", log)
    return pw


SCRATCH = "C:/Users/Alden/AppData/Local/Temp/claude/s/814639538761/scratchpad"


def _load(name):
    import pandas as pd
    path = "output/pairwise_v4.csv" if name == "xgb" else f"{SCRATCH}/pw_{name}.csv"
    return pd.read_csv(path)


def blend(names, weights=None):
    """Logit-average of saved pairwise frames, fixed weights (no fitting)."""
    import numpy as np
    frames = [_load(n) for n in names]
    weights = weights or [1 / len(names)] * len(names)
    out = frames[0][["season", "team_a", "team_b"]].copy()
    z = 0
    for f, wt in zip(frames, weights):
        f = out.merge(f, on=["season", "team_a", "team_b"], how="left")
        assert f.p_a_wins.notna().all()
        p = f.p_a_wins.clip(1e-6, 1 - 1e-6).to_numpy()
        z = z + wt * np.log(p / (1 - p))
    out["p_a_wins"] = 1 / (1 + np.exp(-z))
    return out


@idea
def xgb(lab, holdouts):
    return _load("xgb")


def _probit_scale(pred, margin_sign_y, w):
    """Scale s maximizing weighted log-lik of y ~ Phi(pred / s)."""
    import numpy as np
    from scipy.optimize import minimize_scalar
    from scipy.stats import norm

    def nll(log_s):
        p = np.clip(norm.cdf(pred / np.exp(log_s)), 1e-9, 1 - 1e-9)
        return -(w * (margin_sign_y * np.log(p) + (1 - margin_sign_y) * np.log(1 - p))).sum()
    return float(np.exp(minimize_scalar(nll, bounds=(0, 5), method="bounded").x))


def xgb_margin_fit_predict(params_by_season, seeds=(42, 43, 44, 45, 46)):
    import json
    import numpy as np
    import xgboost as xgb
    from scipy.stats import norm
    from sklearn.model_selection import GroupKFold

    def fit_predict(tr, Xte, holdout, **_):
        p = {k: v for k, v in params_by_season[int(holdout)].items()}
        mk = lambda seed: xgb.XGBRegressor(**p, objective="reg:squarederror", n_jobs=8, random_state=seed)
        # out-of-fold margins on training seasons -> probit scale (tournament rows)
        oof = np.zeros(len(tr.y))
        for f_tr, f_va in GroupKFold(5).split(tr.X, tr.y, tr.season):
            oof[f_va] = mk(seeds[0]).fit(tr.X[f_tr], tr.margin[f_tr], sample_weight=tr.w[f_tr]).predict(tr.X[f_va])
        t = tr.is_tourney
        s = _probit_scale(oof[t], tr.y[t], tr.w[t])
        models = [mk(sd).fit(tr.X, tr.margin, sample_weight=tr.w) for sd in seeds]
        # antisymmetrize: the regressor is only approximately odd in X
        pred = np.mean([(m.predict(Xte) - m.predict(-Xte)) / 2 for m in models], axis=0)
        return norm.cdf(pred / s)
    return fit_predict


@idea
def xgb_margin(lab, holdouts):
    from src.models.stage1 import load_params_by_season
    params = load_params_by_season(open("output/v4_loso_params_by_season.json").read())
    return lab.run(xgb_margin_fit_predict(params), holdouts, verbose=False)


def _mlp(lab, holdouts, split=None, **kw):
    from dataclasses import replace
    return lab.run(make_fit_predict(replace(MLPConfig(), **kw)), holdouts, verbose=False, **(split or {}))


@idea
def mlp_base_b(lab, holdouts):
    return _mlp(lab, holdouts, seeds=(47, 48, 49, 50, 51))


@idea
def blend_xgb_mlp(lab, holdouts):
    return blend(["xgb", "mlp_base"])


@idea
def blend_xgbb_mlpb(lab, holdouts):
    import pandas as pd
    import shutil
    shutil.copy("C:/Users/Alden/AppData/Local/Temp/claude/s/814639538761/scratchpad/new_b.csv",
                f"{SCRATCH}/pw_xgb_b.csv")
    return blend(["xgb_b", "mlp_base_b"])


@idea
def mlp_margin(lab, holdouts):
    return _mlp(lab, holdouts, target="margin")


@idea
def mlp_margin_b(lab, holdouts):
    return _mlp(lab, holdouts, target="margin", seeds=(47, 48, 49, 50, 51))




@idea
def blend_xgb_mlpm(lab, holdouts):
    return blend(["xgb", "mlp_margin"])


@idea
def blend_xgbb_mlpmb(lab, holdouts):
    return blend(["xgb_b", "mlp_margin_b"])


@idea
def blend_xgbm_mlpm(lab, holdouts):
    return blend(["xgb_margin", "mlp_margin"])


@idea
def blend_xgb_xgbm_mlpm(lab, holdouts):
    return blend(["xgb", "xgb_margin", "mlp_margin"])


@idea
def mlpm_allreg(lab, holdouts):
    return _mlp(lab, holdouts, target="margin", split=dict(min_day=0, top_only=False))


@idea
def mlpm_allreg_b(lab, holdouts):
    return _mlp(lab, holdouts, target="margin", seeds=(47, 48, 49, 50, 51), split=dict(min_day=0, top_only=False))


@idea
def blend_xgb_allreg(lab, holdouts):
    return blend(["xgb", "mlpm_allreg"])


@idea
def blend_xgbb_allregb(lab, holdouts):
    return blend(["xgb_b", "mlpm_allreg_b"])
