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


def _ratings(rank=0, l2_int=0.0, decay=0.3):
    import os
    import pickle
    from src.experiments.ratings import fit_season, load_regular
    path = f"{SCRATCH}/ratings_r{rank}_l{l2_int}_d{decay}.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    rs = load_regular()
    out = {int(s): fit_season(g, rank=rank, l2_int=l2_int, time_decay=decay) for s, g in rs.groupby("Season") if s >= 2003}
    pickle.dump(out, open(path, "wb"))
    return out


def with_rating_feature(inner, ratings):
    """Append the season's rating-model predicted margin (a over b) as a column."""
    import numpy as np
    from src.experiments.ratings import predict

    def col(season, a, b):
        out = np.empty(len(a))
        for s in np.unique(season):
            k = season == s
            out[k] = predict(ratings[int(s)], a[k], b[k])
        return out

    def fit_predict(tr, Xte, holdout, a, b, **kw):
        from dataclasses import replace
        extra = col(tr.season, tr.a, tr.b)
        tr2 = replace(tr, X=np.c_[tr.X, extra])
        Xte2 = np.c_[Xte, col(np.full(len(a), holdout), a, b)]
        return inner(tr2, Xte2, holdout=holdout, a=a, b=b, **kw)
    return fit_predict


@idea
def mlpm_allreg_rating(lab, holdouts):
    from dataclasses import replace
    fp = make_fit_predict(replace(MLPConfig(), target="margin"))
    return lab.run(with_rating_feature(fp, _ratings()), holdouts, verbose=False, min_day=0, top_only=False)


@idea
def mlpm_allreg_rating_b(lab, holdouts):
    from dataclasses import replace
    fp = make_fit_predict(replace(MLPConfig(), target="margin", seeds=(47, 48, 49, 50, 51)))
    return lab.run(with_rating_feature(fp, _ratings()), holdouts, verbose=False, min_day=0, top_only=False)


@idea
def blend_xgb_rating(lab, holdouts):
    return blend(["xgb", "mlpm_allreg_rating"])


@idea
def blend_xgbb_ratingb(lab, holdouts):
    return blend(["xgb_b", "mlpm_allreg_rating_b"])


def _xgb_fp(seeds):
    import pandas as pd
    from src.models.matchup import expand_feature_cols
    from src.models.stage1 import Stage1XGB, load_params_by_season
    params = load_params_by_season(open("output/v4_loso_params_by_season.json").read())

    def fp(tr, Xte, holdout, **_):
        cols = [f"f{i}" for i in range(tr.X.shape[1])]
        m = Stage1XGB(seeds=seeds, params_by_season=params, n_threads=8)
        fit = m.fit(pd.DataFrame(tr.X, columns=cols), pd.Series(tr.y), tr.w, tr.season, holdout)
        return fit.predict_proba(pd.DataFrame(Xte, columns=cols))[:, 1]
    return fp


@idea
def xgb_allreg(lab, holdouts):
    return lab.run(_xgb_fp([42, 43, 44, 45, 46]), holdouts, verbose=False, min_day=0, top_only=False)


@idea
def xgb_allreg_b(lab, holdouts):
    return lab.run(_xgb_fp([47, 48, 49, 50, 51]), holdouts, verbose=False, min_day=0, top_only=False)


@idea
def blend_xgballreg_mlp(lab, holdouts):
    return blend(["xgb_allreg", "mlpm_allreg"])


@idea
def blend_xgballregb_mlpb(lab, holdouts):
    return blend(["xgb_allreg_b", "mlpm_allreg_b"])


_HR = dict(min_day=0, top_only=False, holdout_regular=True)


@idea
def xgb_hr(lab, holdouts):
    return lab.run(_xgb_fp([42, 43, 44, 45, 46]), holdouts, verbose=False, **_HR)


@idea
def xgb_hr_b(lab, holdouts):
    return lab.run(_xgb_fp([47, 48, 49, 50, 51]), holdouts, verbose=False, **_HR)


@idea
def mlpm_hr(lab, holdouts):
    return _mlp(lab, holdouts, target="margin", split=_HR)


@idea
def mlpm_hr_b(lab, holdouts):
    return _mlp(lab, holdouts, target="margin", seeds=(47, 48, 49, 50, 51), split=_HR)


@idea
def blend_hr(lab, holdouts):
    return blend(["xgb_hr", "mlpm_hr"])


@idea
def blend_hr_b(lab, holdouts):
    return blend(["xgb_hr_b", "mlpm_hr_b"])


@idea
def xgbt_hr(lab, holdouts):
    import json
    from src.experiments.par import tuned_xgb
    pw, params = tuned_xgb(lab, _HR, [42, 43, 44, 45, 46])
    json.dump({str(k): v for k, v in params.items()}, open(f"{SCRATCH}/xgbt_hr_params.json", "w"), indent=1)
    return pw


@idea
def blend_xgbt_hr(lab, holdouts):
    return blend(["xgbt_hr", "mlpm_hr"])


@idea
def blend_hr_10seed(lab, holdouts):
    return blend(["xgb_hr", "xgb_hr_b", "mlpm_hr", "mlpm_hr_b"])


_HRT = dict(_HR, recency_tau=10.0)


@idea
def xgb_hrt(lab, holdouts):
    return lab.run(_xgb_fp([42, 43, 44, 45, 46]), holdouts, verbose=False, **_HRT)


@idea
def mlpm_hrt(lab, holdouts):
    return _mlp(lab, holdouts, target="margin", split=_HRT)


@idea
def blend_hrt(lab, holdouts):
    return blend(["xgb_hrt", "mlpm_hrt"])


@idea
def xgb_hrt_b(lab, holdouts):
    return lab.run(_xgb_fp([47, 48, 49, 50, 51]), holdouts, verbose=False, **_HRT)


@idea
def mlpm_hrt_b(lab, holdouts):
    return _mlp(lab, holdouts, target="margin", seeds=(47, 48, 49, 50, 51), split=_HRT)


@idea
def blend_hrt_b(lab, holdouts):
    return blend(["xgb_hrt_b", "mlpm_hrt_b"])


FWD = [2013, 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025]


@idea
def fwd_xgb_prod(lab, holdouts):
    return lab.run(_xgb_fp([42, 43, 44, 45, 46]), FWD, verbose=False, forward_only=True)


@idea
def fwd_xgb_final(lab, holdouts):
    return lab.run(_xgb_fp([42, 43, 44, 45, 46]), FWD, verbose=False, forward_only=True, **_HRT)


@idea
def fwd_mlp_final(lab, holdouts):
    return _mlp(lab, FWD, target="margin", split=dict(_HRT, forward_only=True))


@idea
def fwd_xgb_hr(lab, holdouts):
    return lab.run(_xgb_fp([42, 43, 44, 45, 46]), FWD, verbose=False, forward_only=True, **_HR)


@idea
def fwd_mlp_hr(lab, holdouts):
    return _mlp(lab, FWD, target="margin", split=dict(_HR, forward_only=True))


@idea
def fwd_blend_final(lab, holdouts):
    return blend(["fwd_xgb_final", "fwd_mlp_final"])


@idea
def fwd_blend_hr(lab, holdouts):
    return blend(["fwd_xgb_hr", "fwd_mlp_hr"])
