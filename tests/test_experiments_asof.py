"""As-of ratings see only earlier games."""
import numpy as np
import pandas as pd

from src.experiments import asof


def _games(seed=0, n_teams=12, days=range(10, 60, 2), seasons=(2030, 2031)):
    rng = np.random.default_rng(seed)
    rows = []
    for s in seasons:
        for d in days:
            t = rng.permutation(n_teams)
            for a, b in zip(t[::2], t[1::2]):
                r = {"Season": s, "DayNum": d, "WTeamID": 1000 + a, "LTeamID": 1000 + b,
                     "WLoc": "N", "NumOT": 0, "site": int(rng.integers(-1, 2)),
                     "line": float(rng.normal(0, 8))}
                for side, pts in (("W", 80), ("L", 70)):
                    r |= {side + c: v for c, v in {
                        "Score": pts + int(rng.integers(0, 10)), "FGM": 25, "FGA": 58, "FGM3": 7,
                        "FGA3": int(rng.integers(15, 25)), "FTA": 20, "OR": 10, "DR": 24,
                        "TO": int(rng.integers(8, 16))}.items()}
                rows.append(r)
    return pd.DataFrame(rows)


RANKS = pd.DataFrame([(2031, d, "POM", 1000 + t, (t + d) % 12 + 1) for d in (20, 40) for t in range(12)],
                     columns=["Season", "RankingDayNum", "SystemName", "TeamID", "OrdinalRank"])


def test_ratings_ignore_games_lines_and_ranks_on_or_after_the_day():
    g, cut = _games(), 40
    base = asof.build(g, RANKS)
    late = (g.Season == 2031) & (g.DayNum >= cut)
    h = g.copy()
    h.loc[late, ["WScore", "line", "WTO"]] = [150, 40.0, 1]
    r = RANKS.copy()
    r.loc[r.RankingDayNum >= cut, "OrdinalRank"] = 1
    new = asof.build(h, r)
    before = (base.Season < 2031) | (base.DayNum <= cut)
    pd.testing.assert_frame_equal(base[before], new[before])
    assert not np.allclose(base.loc[~before, "off_eff"], new.loc[~before, "off_eff"])
    assert not np.allclose(base.loc[~before, "vegas"], new.loc[~before, "vegas"])


def test_stronger_offense_and_defense_are_rated_so():
    g = _games()
    strong = 1000
    for me, opp in (("W", "L"), ("L", "W")):
        m = g[me + "TeamID"] == strong
        g.loc[m, me + "Score"] = 95
        g.loc[m, opp + "Score"] = 50
    last = asof.build(g, RANKS).query("Season == 2031 and DayNum == 134").set_index("TeamID")
    assert last.off_eff.idxmax() == strong
    assert last.def_eff.idxmin() == strong  # points allowed: lower is better


def test_stale_ranking_is_missing():
    """RANKS ends on day 40: current for day 42, missing by the tournament."""
    r = asof.build(_games(), RANKS).query("Season == 2031").set_index("DayNum").rank_POM
    assert r.loc[42].notna().all()
    assert r.loc[134].isna().all()
