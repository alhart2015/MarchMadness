"""As-of-date team ratings for every Division I team (#69, idea 5).

For each season and each game day D, opponent-adjusted offense and defense
ratings on several box-score stats, a Vegas power rating and ranking
snapshots, all computed from games strictly before D. Day 134 is the
tournament view: everything through Selection Sunday.

Each stat is a ridge regression over team-game sides,
    y(side) = mu + off[team] + def[opponent] + home * site,
shrunk toward CARRY x the team's final regular-season rating a year
earlier. Tournament games are never read.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from src.config import data_path
from src.ingest.raw import MASSEY_SYSTEMS, load_vegas_lines
from src.ingest.team_mapping import TeamResolver, resolve_vegas_names

TOURNEY_VIEW_DAY = 134
CARRY = 0.6
RIDGE = 4.0            # pseudo-games of shrinkage
MAX_LINE = 55.0        # points; larger closing lines are data errors
MAX_LINE_GAP = 15.0    # points from the average computer-rating line
MAX_FLIP_GAP = 10.0    # the same, when the two favor different teams
MAX_LINE_SPREAD = 3.0  # points between two listings of one game
MAX_RANK_AGE = 21      # days; an older ranking snapshot counts as missing
RECENT_HALF_LIFE = 21  # days, for the recent-form ratings
STATS = ["eff", "efg", "tov", "orb", "ftr", "tpr"]
SYSTEMS = [s for s in MASSEY_SYSTEMS if s in ("POM", "SAG", "MOR", "WOL", "DOL", "COL")]


def plausible_lines(v: pd.DataFrame) -> pd.Series:
    """False for corrupt lines: the files hold entries like -489 and -158,
    and some flipped signs, mostly at neutral sites in 2022.

    Smaller opposite-sign gaps are kept. Against game results those lines
    beat the computer average, so they are real disagreements; a line of 0
    is likewise a real pick'em."""
    off = (v["line"] - v["lineavg"]).abs()
    flipped = (v["line"] * v["lineavg"] < 0) & (off > MAX_FLIP_GAP)
    return (v["line"].abs() <= MAX_LINE) & ~(off > MAX_LINE_GAP) & ~flipped


def match_lines(games: pd.DataFrame, lines: pd.DataFrame) -> np.ndarray:
    """The closing line of each game, positive = winner favored; NaN without
    one. lines: Season, day, home, road (TeamIDs), line.

    Lines match on their own date first. The sources can differ by a day
    on late games, so a game still without a line then takes one a day off,
    but only one no other game claimed: teams that met on consecutive days
    (2021) must not trade lines.

    A neutral-site game can be listed twice, once with each team at home.
    Listings are merged whatever the order of the teams, so the result never
    decides which one is read; listings that contradict each other give no
    line."""
    listed: dict[tuple, list[float]] = {}
    for s, d, h, r, x in zip(lines.Season, lines.day, lines.home, lines.road, lines.line):
        key = (int(s), int(d), int(min(h, r)), int(max(h, r)))
        listed.setdefault(key, []).append(float(x) if h < r else -float(x))
    # Positive = the lower TeamID favored.
    free = {k: sum(x) / len(x) for k, x in listed.items() if max(x) - min(x) <= MAX_LINE_SPREAD}
    out = np.full(len(games), np.nan)
    keys = list(zip(games.Season, games.DayNum, games.WTeamID, games.LTeamID))
    for shift in (0, -1, 1):
        for i, (s, d, w, l) in enumerate(keys):
            if not np.isnan(out[i]):
                continue
            key = (s, d + shift, min(w, l), max(w, l))
            if key in free:
                out[i] = free.pop(key) * (1 if w < l else -1)
    return out


def load_games() -> pd.DataFrame:
    """Regular-season games, one row each, with the closing line
    (positive = winner favored) where there is a plausible one."""
    mania = data_path("mania_dir")
    g = pd.read_csv(mania / "MRegularSeasonDetailedResults.csv")
    g["site"] = g["WLoc"].map({"H": 1, "A": -1, "N": 0})

    v = load_vegas_lines()
    v = v[plausible_lines(v)]
    resolver = TeamResolver(pd.read_csv(mania / "MTeams.csv"),
                            pd.read_csv(mania / "MTeamSpellings.csv", encoding="latin-1"),
                            pd.read_csv(data_path("team_overrides")))
    names = resolve_vegas_names(v, resolver)
    zero = {int(s): datetime.strptime(str(z).strip(), "%m/%d/%Y") for s, z in
            pd.read_csv(mania / "MSeasons.csv")[["Season", "DayZero"]].values}
    lines = pd.DataFrame({
        "Season": v["season"], "home": v["home"].map(names), "road": v["road"].map(names),
        "day": (pd.to_datetime(v["date"], format="%m/%d/%Y", errors="coerce")
                - v["season"].map(zero)).dt.days,
        "line": v["line"]}).dropna()
    g["line"] = match_lines(g, lines)
    return g.sort_values(["Season", "DayNum", "WTeamID"]).reset_index(drop=True)


def _sides(g: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per-game arrays of shape (n, 2): column 0 the winner's side."""
    col = lambda c: np.column_stack([g["W" + c], g["L" + c]]).astype(float)
    fga, fgm, tpa, tpm = col("FGA"), col("FGM"), col("FGA3"), col("FGM3")
    fta, orb, drb, to, pts = col("FTA"), col("OR"), col("DR"), col("TO"), col("Score")
    poss = (fga - orb + to + 0.475 * fta).mean(1, keepdims=True).clip(min=30)
    reg_poss = poss[:, 0] * 40 / (40 + 5 * g["NumOT"].to_numpy(float))
    return {
        "eff": 100 * pts / poss,
        "efg": 100 * (fgm + 0.5 * tpm) / fga.clip(min=1),
        "tov": 100 * to / poss,
        "orb": 100 * orb / (orb + drb[:, ::-1]).clip(min=1),
        "ftr": 100 * fta / fga.clip(min=1),
        "tpr": 100 * tpa / fga.clip(min=1),
        "_poss": reg_poss,
    }


class _Ridge:
    """Incremental weighted ridge toward a prior mean; old games can decay."""

    def __init__(self, n_params, n_targets, pen, prior):
        self.A = np.zeros((n_params, n_params))
        self.b = np.zeros((n_params, n_targets))
        self.pen, self.prior = pen, prior

    def decay(self, f):
        self.A *= f
        self.b *= f

    def add(self, idx, val, y):
        """Rows given as column indices idx (n, k) and values val (n, k)."""
        X = np.zeros((len(idx), len(self.A)))
        np.add.at(X, (np.arange(len(idx))[:, None], idx), val)
        self.A += X.T @ X
        self.b += X.T @ y

    def solve(self):
        return np.linalg.solve(self.A + np.diag(self.pen),
                               self.b + self.pen[:, None] * self.prior)


LEAGUE = {"eff": 102.0, "efg": 50.0, "tov": 19.0, "orb": 32.0, "ftr": 36.0, "tpr": 34.0}


def feature_names() -> list[str]:
    off = [f"off_{s}" for s in STATS] + ["off_recent"]
    dfn = [f"def_{s}" for s in STATS] + ["def_recent"]
    return off + dfn + ["tempo", "vegas", "vegas_n", "games", "rest",
                        "prior_off", "prior_def"] + [f"rank_{s}" for s in SYSTEMS]


def season_ratings(g: pd.DataFrame, ranks: pd.DataFrame, prior: dict | None):
    """(frame of ratings per (DayNum, TeamID), final ratings for next season's
    prior) for one season's games."""
    teams = np.unique(np.r_[g["WTeamID"], g["LTeamID"]])
    n, pos = len(teams), {t: i for i, t in enumerate(teams)}
    w, l = g["WTeamID"].map(pos).to_numpy(), g["LTeamID"].map(pos).to_numpy()
    site, day = g["site"].to_numpy(float), g["DayNum"].to_numpy()
    sides = _sides(g)
    Y = np.stack([sides[s] - LEAGUE[s] for s in STATS], axis=-1)  # (games, 2, stats)

    def prior_for(key, width):
        out = np.zeros((n, width))
        if prior is not None:
            for t, i in pos.items():
                if t in prior["pos"]:
                    out[i] = prior[key][prior["pos"][t]]
        return CARRY * out

    k = len(STATS)
    p_off, p_def = prior_for("off", k), prior_for("def", k)
    p_tempo, p_vegas = prior_for("tempo", 1), prior_for("vegas", 1)
    pen2 = np.r_[np.full(2 * n, RIDGE), 1.0, 1.0]          # off, def, mu, home
    main = _Ridge(2 * n + 2, k, pen2, np.vstack([p_off, p_def, np.zeros((2, k))]))
    recent = _Ridge(2 * n + 2, 1, pen2, np.vstack([p_off[:, :1], p_def[:, :1], np.zeros((2, 1))]))
    pen1 = np.r_[np.full(n, RIDGE), 1.0]
    tempo = _Ridge(n + 1, 1, pen1, np.vstack([p_tempo, [[0.0]]]))
    # Lines are far less noisy than results, so they need less shrinkage.
    vegas = _Ridge(n + 1, 1, np.r_[np.full(n, 0.5), 1.0], np.vstack([p_vegas, [[0.0]]]))

    rank_tab = {}
    for s in SYSTEMS:
        r = ranks[ranks["SystemName"] == s]
        rank_tab[s] = [(d, grp.set_index("TeamID")["OrdinalRank"]) for d, grp in
                       r.groupby("RankingDayNum")]

    n_games, n_lines, last_day = np.zeros(n), np.zeros(n), np.full(n, -30.0)
    frames, prev = [], None
    for D in [*np.unique(day), TOURNEY_VIEW_DAY]:
        so, sr, st, sv = main.solve(), recent.solve(), tempo.solve(), vegas.solve()
        f = np.column_stack([so[:n], sr[:n], so[n:2 * n], sr[n:2 * n], st[:n], sv[:n],
                             n_lines, n_games, np.clip(D - last_day, 0, 14),
                             p_off[:, 0], p_def[:, 0]])
        rk = []
        for s in SYSTEMS:
            snaps = [x for d, x in rank_tab[s] if D - MAX_RANK_AGE <= d < D]
            rk.append(-np.log(snaps[-1].reindex(teams).to_numpy(float)) if snaps else np.full(n, np.nan))
        df = pd.DataFrame(np.column_stack([f, *rk]), columns=feature_names())
        df.insert(0, "TeamID", teams)
        df.insert(0, "DayNum", D)
        frames.append(df)
        if D == TOURNEY_VIEW_DAY:
            break
        # Only now do day D's games enter.
        if prev is not None:
            recent.decay(0.5 ** ((D - prev) / RECENT_HALF_LIFE))
        prev = D
        m = day == D
        a, b, h = w[m], l[m], site[m]
        one = np.ones(len(a))
        for me, opp, sgn, c in ((a, b, h, 0), (b, a, -h, 1)):
            idx = np.column_stack([me, n + opp, np.full(len(a), 2 * n), np.full(len(a), 2 * n + 1)])
            val = np.column_stack([one, one, one, sgn])
            main.add(idx, val, Y[m, c])
            recent.add(idx, val, Y[m, c, :1])
        tempo.add(np.column_stack([a, b, np.full(len(a), n)]), np.ones((len(a), 3)),
                  sides["_poss"][m][:, None] - 68.0)
        line = g["line"].to_numpy()[m]
        has = ~np.isnan(line)
        if has.any():
            vegas.add(np.column_stack([a, b, np.full(len(a), n)])[has],
                      np.column_stack([one, -one, h])[has], line[has][:, None])
            np.add.at(n_lines, np.r_[a[has], b[has]], 1)
        np.add.at(n_games, np.r_[a, b], 1)
        last_day[np.r_[a, b]] = D
    final = {"pos": pos, "off": so[:n], "def": so[n:2 * n], "tempo": st[:n], "vegas": sv[:n]}
    return pd.concat(frames, ignore_index=True), final


def build(games: pd.DataFrame | None = None, ranks: pd.DataFrame | None = None) -> pd.DataFrame:
    """Ratings for every (Season, DayNum, TeamID)."""
    games = load_games() if games is None else games
    if ranks is None:
        parts = [c[c["SystemName"].isin(SYSTEMS)] for c in
                 pd.read_csv(data_path("mania_dir") / "MMasseyOrdinals.csv", chunksize=1_000_000)]
        ranks = pd.concat(parts)
    out, prior, prev = [], None, None
    for season, g in games.groupby("Season"):
        use = prior if prev == season - 1 else None
        f, prior = season_ratings(g, ranks[ranks["Season"] == season], use)
        f.insert(0, "Season", season)
        out.append(f)
        prev = season
    return pd.concat(out, ignore_index=True)
