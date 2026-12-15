"""MarginMLP and the production blend (src/models/mlp.py, stage1.py)."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.models.loso import TrainingRows, run_loso
from src.models.mlp import MarginMLP, MLPConfig
from src.models.stage1 import LogitBlend, Stage1Blend
from tests.test_models.test_loso import SEASONS, SpyModel, _feature_set

FAST = MLPConfig(hidden=(8,), max_epochs=60, patience=10, min_epochs=5)
CPU = torch.device("cpu")


def _rows(n_seasons=6, games=40, seed=0):
    """Synthetic games: margin = 10 * (strength diff) + noise."""
    rng = np.random.default_rng(seed)
    X, m, s, t = [], [], [], []
    for season in range(2000, 2000 + n_seasons):
        d = rng.normal(size=(games, 3))
        mg = 10 * d[:, 0] + rng.normal(scale=5, size=games)
        for i in range(games):
            X += [d[i], -d[i]]
            m += [mg[i], -mg[i]]
            s += [season, season]
            t += [i < games // 2] * 2
    X = pd.DataFrame(np.array(X), columns=["a_diff", "b_diff", "c_diff"])
    m = np.array(m)
    return TrainingRows(X, pd.Series((m > 0).astype(int)), np.ones(len(m)), np.array(s), m,
                        np.array(t), tune=None)


def test_mlp_is_antisymmetric_and_learns_the_signal():
    rows = _rows()
    fitted = MarginMLP(seeds=[1, 2], config=FAST, device=CPU).fit(rows, holdout=2010)
    x = pd.DataFrame(np.random.default_rng(1).normal(size=(50, 3)), columns=rows.X.columns)
    p = fitted.predict_proba(x)[:, 1]
    q = fitted.predict_proba(-x)[:, 1]
    np.testing.assert_allclose(p + q, 1.0, atol=1e-6)
    assert np.corrcoef(p, x["a_diff"])[0, 1] > 0.9
    assert fitted.predict_proba(x).shape == (50, 2)


def test_mlp_is_deterministic_and_records_epochs():
    rows = _rows()
    x = rows.X.iloc[:20]
    m1, m2 = MarginMLP([3], FAST, CPU), MarginMLP([3], FAST, CPU)
    p1 = m1.fit(rows, holdout=2010).predict_proba(x)
    p2 = m2.fit(rows, holdout=2010).predict_proba(x)
    np.testing.assert_array_equal(p1, p2)
    assert list(m1.best_epochs_) == [2010] and len(m1.best_epochs_[2010]) == 1


def test_mlp_runs_through_loso():
    res = run_loso(_feature_set(), MarginMLP([1], FAST, CPU), holdouts=[2005], verbose=False)
    assert res.pairwise.p_a_wins.between(0, 1).all()
    assert len(res.per_season) == 1


class Const:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        p = np.full(len(X), self.p)
        return np.column_stack([1 - p, p])


def test_logit_blend_averages_logits():
    X = pd.DataFrame({"x": [0.0, 1.0]})
    blend = LogitBlend([Const(0.8), Const(0.5)], [0.5, 0.5])
    z = 0.5 * np.log(0.8 / 0.2)
    np.testing.assert_allclose(blend.predict_proba(X)[:, 1], 1 / (1 + np.exp(-z)))
    np.testing.assert_allclose(LogitBlend([Const(0.3)], [1.0]).predict_proba(X)[:, 1], 0.3)


def test_stage1_blend_fits_every_member_on_the_same_rows():
    spies = [SpyModel(), SpyModel()]
    run_loso(_feature_set(), Stage1Blend(spies), holdouts=[2004], verbose=False)
    assert spies[0].calls[0]["rows"] is spies[1].calls[0]["rows"]
    with pytest.raises(ValueError, match="one weight per member"):
        Stage1Blend(spies, weights=[0.7, 0.7])


def test_stage1_blend_exposes_the_tuners_params():
    class Tuner(SpyModel):
        tuned_params_ = {2004: {"max_depth": 3}}

    assert Stage1Blend([SpyModel(), Tuner()]).tuned_params_ == {2004: {"max_depth": 3}}
    assert Stage1Blend([SpyModel()]).tuned_params_ == {}


def test_mlp_validates_only_on_tournament_seasons(monkeypatch):
    """Seasons without tournament rows (the target's regular season, an
    unplayed tournament) are never drawn for early stopping."""
    import dataclasses

    import src.models.mlp as mlp

    base = _rows(n_seasons=6)
    keep = np.isin(base.season, [2000, 2001, 2002])  # only these keep tournament rows
    rows = dataclasses.replace(base, is_tourney=base.is_tourney & keep)
    val_seasons = []
    real = mlp._train

    def spy(cfg, X, m, w, seed, epochs, device, val=None):
        if val is not None:
            val_seasons.append(len(val[0]))
        return real(cfg, X, m, w, seed, epochs, device, val)

    monkeypatch.setattr(mlp, "_train", spy)
    MarginMLP(seeds=range(8), config=FAST, device=CPU).fit(rows, holdout=2010)
    per_season = int((rows.is_tourney & (rows.season == 2000)).sum())
    # min(4, 3 - 1) = 2 tournament seasons per draw, every seed
    assert val_seasons == [2 * per_season] * 8


def test_mlp_rejects_a_single_tournament_season():
    import dataclasses

    base = _rows(n_seasons=3)
    rows = dataclasses.replace(base, is_tourney=base.is_tourney & (base.season == 2000))
    with pytest.raises(ValueError, match="at least two seasons"):
        MarginMLP([1], FAST, CPU).fit(rows, holdout=2010)
