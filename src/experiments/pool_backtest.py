"""Would the pool picks have won? Every LOSO season replayed with its real results (#91).

    python -m src.experiments.pool_backtest [--seasons 2003,2004] [--out PATH]

A check, not a gate: one real tournament per season says little about a
chance of a few percent. Three parts:

1. For each season the production searches (run_bracket, run_pick10) choose
   entries from the LOSO probabilities; each is then placed in pools of public
   entrants in the real tournament. Printed: the P(first) the simulations
   claimed, what the real results gave, and the paired gain over the
   bracket (or pick) with the most expected points.
2. The same claims if the truth is less or more confident than the model.
3. The confidence the model should have had, from every tournament game: the
   slope of the outcomes on its log odds (1 = right, below 1 = overconfident).
   Games are many, so this says which of the truths in part 2 is plausible.

Public picks exist only for 2025 and 2026, so the public is a stand-in for
every season: strengths per round from seed, KenPom rank and AP rank, fitted
on those two. It gives the most popular champion 28-29% of brackets there, the
real public 28-31%; "top-heavy" sharpens the last two rounds (34-35%), to show
how much a more lopsided crowd matters.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.bracket.slots import load_season_bracket, pairwise_prob_fn
from src.config import data_path, pool_config, round_scoring
from src.ingest.raw import latest_rankings, load_tourney_results
from src.pool import run_bracket, run_pick10
from src.pool.bracket_pool import Pool, scores, slot_points
from src.pool.field import build_field
from src.pool.pick10 import Rules, best_expected, expected_value, sample_entries, team_points, team_seeds
from src.pool.public import fit_strengths, load_public_picks, pick_rates, sample_brackets, shares

PAIRWISE = "output/pairwise_v8.csv"
PUBLIC_SEASONS = (2025, 2026)
PUBLICS = {"fitted": 1.0, "top-heavy": 1.6}  # power on the strengths of rounds 5 and 6
TRUTHS = (0.8, 1.0, 1.25)
UNRANKED = 50       # AP rank given to a team outside the poll
REAL_CROWD = 40_000  # public entrants scored on the real tournament
REPORT_BLOCKS = 4    # blocks of simulations behind each claim; the searches keep their own
WORKERS, THREADS = 12, 4  # about 3 GB each
# Games awarded without being played: (winner, loser). The loser has no LOSO
# probabilities, since the frame is built from teams with a result.
NO_CONTEST = {2021: (1332, 1433)}  # Oregon over VCU


def add_no_contests(results: pd.DataFrame) -> pd.DataFrame:
    extra = [{"Season": s, "WTeamID": w, "LTeamID": l} for s, (w, l) in NO_CONTEST.items()]
    return pd.concat([results, pd.DataFrame(extra)], ignore_index=True)


def fill_missing_teams(pairwise: pd.DataFrame, bracket) -> pd.DataFrame:
    """The season's rows, with each seeded team the frame lacks given the mean
    probabilities of the other teams with its seed number."""
    rows = pairwise[pairwise.season == bracket.season]
    have = set(rows.team_a) | set(rows.team_b)
    p = pairwise_prob_fn(rows, bracket.season)
    seed = {t: s[1:3] for t, s in bracket.team_to_seed.items()}
    added = []
    for team in sorted(set(seed) - have):
        like = [t for t in have if seed[t] == seed[team]]
        for other in sorted(have):
            q = float(np.mean([p(t, other) for t in like if t != other]))
            a, b = sorted((team, other))
            added.append((bracket.season, a, b, q if a == team else 1 - q))
        if len(set(seed) - have) > 1:
            raise ValueError(f"{bracket.season}: more than one team missing from the frame")
    return pd.concat([rows, pd.DataFrame(added, columns=["season", "team_a", "team_b", "p_a_wins"])],
                     ignore_index=True) if added else rows


def load_field(season: int, pairwise: pd.DataFrame, results: pd.DataFrame):
    """(field, seed numbers, the real bracket)."""
    bracket = load_season_bracket(season)
    p = pairwise_prob_fn(fill_missing_teams(pairwise, bracket), season)
    field = build_field(bracket, p, run_bracket.first_four_winners(bracket, results))
    truth = run_bracket.actual_bracket(field, results)
    if truth is None:
        raise ValueError(f"{season}: results are incomplete")
    return field, team_seeds(field, bracket), truth


def load_ranks() -> pd.Series:
    """(system, season, team) -> last pre-tournament KenPom and AP rank."""
    m = pd.read_csv(data_path("mania_dir") / "MMasseyOrdinals.csv")
    m = latest_rankings(m[m.SystemName.isin(["POM", "AP"])])
    return m.set_index(["SystemName", "Season", "TeamID"])["OrdinalRank"]


def public_features(field, seeds, ranks: pd.Series) -> np.ndarray:
    pom = ranks["POM"][field.season].reindex(field.teams)
    if pom.isna().any():
        raise ValueError(f"{field.season}: no KenPom rank for {list(pom.index[pom.isna()])}")
    ap = ranks["AP"][field.season].reindex(field.teams).fillna(UNRANKED)
    return np.c_[seeds, np.log(seeds), np.log(pom), np.log(ap)]


def slot_teams(field) -> list[np.ndarray]:
    """For each slot, the teams that can reach it."""
    below = []
    for j in range(len(field.slots)):
        below.append(np.concatenate([[child] if is_team else below[child] for child, is_team in
                                     ((field.left[j], field.left_team[j]), (field.right[j], field.right_team[j]))]))
    return below


def fit_public(fields: list, ranks: pd.Series) -> np.ndarray:
    """(7, features) weights of log pick strength per round, on the seasons
    with public picks; teams count by how often they are picked. Strengths
    only compare teams that can meet, so every slot has its own offset."""
    coef = np.zeros((7, 4))
    parts = []
    for field, seeds in fields:
        q = shares(field, load_public_picks(field.season))
        parts.append((field, public_features(field, seeds, ranks), q, fit_strengths(field, q)))
    for r in range(1, 7):
        x, y, w = [], [], []
        for field, f, q, s in parts:
            slots = slot_teams(field)
            for t in (slots[j] for j in np.flatnonzero(field.rounds == r)):
                weight = q[t, r] + 1e-4
                logs = np.log(np.maximum(s[t, r], 1e-7))
                y.append(logs - np.average(logs, weights=weight))
                x.append(f[t] - np.average(f[t], axis=0, weights=weight))
                w.append(np.sqrt(weight))
        w = np.concatenate(w)
        coef[r] = np.linalg.lstsq(np.concatenate(x) * w[:, None], np.concatenate(y) * w, rcond=None)[0]
    return coef


def public_strengths(coef: np.ndarray, features: np.ndarray, sharpen: float = 1.0) -> np.ndarray:
    logs = features @ coef.T
    logs[:, 5:] *= sharpen
    s = np.exp(logs - logs.max(0))
    s[:, 0] = 0
    return s


def replay(job) -> list[dict]:
    """One season against one public: a row per game, pool size and entry."""
    field, seeds, truth, public, strengths = job
    run_bracket.THREADS = run_pick10.THREADS = THREADS
    rng = np.random.default_rng(field.season)
    points, rules, pool = slot_points(field, round_scoring()), Rules(), pool_config("pick10")
    n10, payouts = pool["entrants"], tuple(pool["payouts"])
    truths = {k: run_bracket.tempered(field, k) for k in TRUTHS}
    rows = []

    def add(game, n, entry, sims, real, champion=None):
        """sims: truth -> (pool, our scores)."""
        row = {"season": field.season, "public": public, "game": game, "pool": n, "entry": entry}
        for k, (p, ours) in sims.items():
            row[f"claimed x{k}"] = p.metrics(ours, ("top1",))["top1"]
        real_pool, ours = real
        row |= {"real": real_pool.metrics(ours, ("top1",))["top1"], "real pts": int(ours[0]),
                "real beaten": real_pool.metrics(ours, ("beaten",))["beaten"]}
        if game == "pick10":
            p, sim = sims[1.0]
            row |= {"claimed $": p.values(sim, payouts).mean(), "real $": real_pool.values(ours, payouts).mean()}
        else:
            row |= {"claimed title": titles[champion], "real title": float(champion == truth[-1])}
        rows.append(row)

    best = run_bracket.choose_brackets(field, strengths, points, rng)
    sets = {k: run_bracket.simulation_set(f, strengths, points, rng, REPORT_BLOCKS)
            for k, f in truths.items()}
    titles = np.bincount(sets[1.0][0][:, -1], minlength=len(field.teams)) / len(sets[1.0][0])
    crowd = scores(sample_brackets(field, strengths, REAL_CROWD, rng), truth[None], points)
    chalk = field.fill()
    for n in run_bracket.SIZES:
        for entry, b in (("chalk", chalk), ("pick", best[n, "top1"])):
            add("bracket", n, entry, {k: (p[n], scores(b, w, points)) for k, (w, p) in sets.items()},
                (Pool.build(crowd, n), scores(b, truth[None], points)), int(b[-1]))

    share = pick_rates(field, strengths)
    model = expected_value(run_pick10.reach_table(field, sets[1.0][0]), seeds, rules)
    weight, tau = next(iter(run_pick10.OPPONENTS.values()))
    public_value = expected_value(share, seeds, rules)
    opponents = (weight * public_value + (1 - weight) * model, tau)
    most = best_expected(model, seeds, rules)
    picks = run_pick10.choose_picks(field, seeds, opponents, rules, n10, {"winnings": payouts},
                                    (most, best_expected(public_value, seeds, rules)), rng)
    sets = {k: run_pick10.simulation_set(f, seeds, {"": opponents}, rules, n10, rng, REPORT_BLOCKS)
            for k, f in truths.items()}
    real_pts = team_points(truth[None], seeds, rules)
    crowd = run_pick10.totals(real_pts, sample_entries(opponents[0], seeds, REAL_CROWD, tau, rng, rules))
    for entry, pk in (("chalk", most), ("pick", picks["winnings"])):
        add("pick10", n10, entry, {k: (p[""], run_pick10.totals(t, pk)) for k, (t, p) in sets.items()},
            (Pool.build(crowd, n10), run_pick10.totals(real_pts, pk)))
    return rows


def mean_se(x) -> str:
    x = np.asarray(x, float)
    return f"{x.mean():+.3f} ({x.std(ddof=1) / np.sqrt(len(x)):.3f})" if len(x) > 1 else f"{x.mean():+.3f}"


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """Means over seasons; gains are paired by season, with standard errors."""
    out = []
    for (public, game, n), g in rows.groupby(["public", "game", "pool"], sort=False):
        pick, chalk = (g[g.entry == e].set_index("season") for e in ("pick", "chalk"))
        gain = pick["real"] - chalk["real"]
        row = {"public": public, "game": game, "pool": n, "seasons": len(pick), "1/N": round(1 / n, 3)}
        for name, e in (("chalk", chalk), ("pick", pick)):
            row |= {f"{name} claimed": round(e["claimed x1.0"].mean(), 3), f"{name} real": mean_se(e["real"])}
        row |= {f"gain x{k}": round((pick[f"claimed x{k}"] - chalk[f"claimed x{k}"]).mean(), 3) for k in TRUTHS}
        row["real gain"] = mean_se(gain)
        out.append(row)
    return pd.DataFrame(out)


def logistic(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(weights, standard errors clustered by group) of a logistic regression
    with no intercept."""
    k = np.zeros(x.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-x @ k))
        bread = np.linalg.inv((x * (p * (1 - p))[:, None]).T @ x)
        k = k + bread @ (x.T @ (y - p))
    score = pd.DataFrame(x * (y - 1 / (1 + np.exp(-x @ k)))[:, None]).groupby(groups).sum().to_numpy()
    return k, np.sqrt(np.diag(bread @ score.T @ score @ bread))


def confidence(fields: list, strengths: list) -> pd.DataFrame:
    """Slope of real outcomes on the model's log odds (no intercept: a game
    has no first team), errors clustered by season. "public" is the weight the
    public's log odds earn beside the model's: above 0, the model should move
    toward the public where they disagree; below 0, away from it."""
    rows = []
    for (field, _, truth), s in zip(fields, strengths):
        a, b = field.sides(truth)
        p = np.clip(field.prob[a, b], 1e-6, 1 - 1e-6)
        played = np.ones(len(truth), bool)
        if field.season in NO_CONTEST:
            pair = [field.index[t] for t in NO_CONTEST[field.season]]
            played = ~(np.isin(a, pair) & np.isin(b, pair))
        rows.append(pd.DataFrame({"season": field.season, "round": field.rounds, "model": np.log(p / (1 - p)),
                                  "public": np.log(s[a, field.rounds] / s[b, field.rounds]),
                                  "y": (truth == a).astype(float)})[played])
    d = pd.concat(rows)
    out = []
    for name, g in (("all", d), ("rounds 1-2", d[d["round"] <= 2]), ("rounds 3-6", d[d["round"] >= 3])):
        y, season = g["y"].to_numpy(), g["season"].to_numpy()
        (slope,), (se,) = logistic(g[["model"]].to_numpy(), y, season)
        both, both_se = logistic(g[["model", "public"]].to_numpy(), y, season)
        out.append({"games": name, "n": len(g), "slope": slope, "se": se, "model beside public": both[0],
                    "se ": both_se[0], "public": both[1], " se": both_se[1]})
    return pd.DataFrame(out).round(3)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seasons", default=None, help="comma-separated (default: every season of the frame)")
    ap.add_argument("--pairwise", default=PAIRWISE)
    ap.add_argument("--out", default="output/pool_backtest.csv", help="a row per season, public, pool and entry")
    args = ap.parse_args(argv)
    pairwise, results, ranks = pd.read_csv(args.pairwise), add_no_contests(load_tourney_results()), load_ranks()
    seasons = [int(s) for s in args.seasons.split(",")] if args.seasons else sorted(pairwise.season.unique())
    fields = {int(s): load_field(int(s), pairwise, results) for s in {*seasons, *PUBLIC_SEASONS}}
    coef = fit_public([fields[s][:2] for s in PUBLIC_SEASONS], ranks)
    features = {s: public_features(*fields[s][:2], ranks) for s in seasons}
    print(confidence([fields[s] for s in seasons], [public_strengths(coef, features[s]) for s in seasons])
          .to_string(index=False), flush=True)
    jobs = [(*fields[s], name, public_strengths(coef, features[s], sharpen))
            for s in seasons for name, sharpen in PUBLICS.items()]
    with ProcessPoolExecutor(min(WORKERS, len(jobs))) as ex:
        rows = pd.DataFrame([r for part in ex.map(replay, jobs) for r in part])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out, index=False)
    pd.set_option("display.width", 250)
    print(summarize(rows).to_string(index=False))
    b = rows[(rows.game == "bracket")].groupby(["public", "pool", "entry"], sort=False)
    print(b[["claimed title", "real title", "real pts", "real beaten"]].mean().round(3).to_string())
    print(rows[rows.game == "pick10"].groupby(["public", "entry"], sort=False)[["claimed $", "real $"]]
          .agg(["mean", "sem"]).round(1).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
