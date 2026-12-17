"""Pick-10 pool entries for a season with public picks (2025 so far).

    python -m src.pool.run_pick10 [--season 2025] [--pairwise output/pairwise_v8.csv]

For each pool size and opponent temperature, the 10 teams that maximize
P(first), P(top 3) and the share of entrants beaten, chosen on one set of
simulations and reported on an independent one, next to the pick with the
most expected points. Each chosen pick is also scored against opponents of
the other temperatures and under a truth less or more confident than the
model, or in tournaments drawn from the public's own beliefs (the public
right where it disagrees with the model), and in the real tournament.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.bracket.slots import load_season_bracket, pairwise_prob_fn
from src.config import data_path
from src.ingest.raw import load_tourney_results
from src.pool.bracket_pool import Pool, reach
from src.pool.field import Field, build_field
from src.pool.pick10 import (Rules, best_expected, entry_scores, expected_value, local_search,
                             sample_entries, team_points, team_seeds)
from src.pool.public import fit_strengths, load_public_picks, sample_brackets, shares
from src.pool.run_bracket import actual_bracket, first_four_winners, tempered

SIZES = (25, 50, 100, 200)
TAUS = (1.0, 2.0, 4.0)   # opponent temperature, points: a guess, so several
GOALS = ("top1", "top3", "beaten")
N_SIMS = 10_000
N_OPPONENTS = 5_000
STRESS = (0.8, 1.25)


def reach_table(field: Field, winners: np.ndarray) -> np.ndarray:
    out = np.zeros((len(field.teams), 7))
    for r in range(1, 7):
        out[:, r] = reach(winners, field, r)
    return out


def simulation_set(field, seeds, public_value, rules, rng, winners=None):
    """Team points in N_SIMS tournaments (drawn from `field`, or `winners`
    if given), and pools for every (size, tau)."""
    if winners is None:
        winners = field.simulate(N_SIMS, rng)
    pts = team_points(winners, seeds, rules)
    pools = {}
    for tau in TAUS:
        opp = entry_scores(pts, sample_entries(public_value, seeds, N_OPPONENTS, tau, rng, rules))
        opp = np.rint(opp).astype(np.int32)
        for n in SIZES:
            pools[n, tau] = Pool.build(opp, n, rng)
    return pts, pools


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--season", type=int, default=2025)
    ap.add_argument("--pairwise", default="output/pairwise_v8.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rules = Rules()
    results = load_tourney_results()
    bracket = load_season_bracket(args.season)
    p = pairwise_prob_fn(pd.read_csv(args.pairwise), args.season)
    field = build_field(bracket, p, first_four_winners(bracket, results))
    seeds = team_seeds(field, bracket)
    q = shares(field, load_public_picks(args.season))
    public_value = expected_value(q, seeds, rules)
    names = pd.read_csv(data_path("mania_dir") / "MTeams.csv").set_index("TeamID")["TeamName"]
    label = lambda pick: ", ".join(f"{names[int(field.teams[i])]} ({seeds[i]})"
                                   for i in sorted(pick, key=lambda i: (seeds[i], i)))

    rng = np.random.default_rng(args.seed)
    search_pts, search = simulation_set(field, seeds, public_value, rules, rng)
    test_pts, test = simulation_set(field, seeds, public_value, rules, rng)
    stress = {f"x{k}": simulation_set(tempered(field, k), seeds, public_value, rules, rng) for k in STRESS}
    # The public right: tournaments drawn from the public's own bracket beliefs.
    public_w = sample_brackets(field, fit_strengths(field, q), N_SIMS, rng)
    stress["public"] = simulation_set(field, seeds, public_value, rules, rng, winners=public_w)
    model_value = expected_value(reach_table(field, field.simulate(N_SIMS, rng)), seeds, rules)

    ev_pick = best_expected(model_value, seeds, rules)
    crowd_pick = best_expected(public_value, seeds, rules)
    print(f"{args.season}: pool sizes {SIZES}; opponent tau {TAUS}; {N_SIMS} tournaments per set")
    print(f"  most expected points (model): {label(ev_pick)}")
    print(f"  most expected points (public's view): {label(crowd_pick)}")
    top = np.argsort(-(model_value - public_value))
    print("  model minus public expected points, top and bottom 5: "
          + "; ".join(f"{names[int(field.teams[i])]} ({seeds[i]}) {model_value[i] - public_value[i]:+.1f}"
                      for i in np.r_[top[:5], top[-5:]]), flush=True)

    truth = actual_bracket(field, results)
    if truth is not None:
        real_pts = team_points(truth[None], seeds, rules)
        real_opp = {tau: entry_scores(real_pts, sample_entries(public_value, seeds, N_OPPONENTS, tau, rng, rules))[0]
                    for tau in TAUS}

    rows = []
    for n in SIZES:
        for tau in TAUS:
            chosen = {"max exp pts": ev_pick}
            for goal in GOALS:
                judge = lambda pk: search[n, tau].metrics(np.rint(entry_scores(search_pts, pk)).astype(np.int32))[goal]
                runs = [local_search(s, judge, seeds, rules) for s in (ev_pick, crowd_pick)]
                chosen[f"best {goal}"] = max(runs, key=lambda r: r[1])[0]
            for tag, pk in chosen.items():
                ours = lambda pts: np.rint(entry_scores(pts, pk)).astype(np.int32)
                m = test[n, tau].metrics(ours(test_pts))
                row = {"pool": n, "tau": tau, "pick": tag, **{k: round(v, 4) for k, v in m.items()},
                       "exp pts": round(float(ours(test_pts).mean()), 1)}
                for other in TAUS:
                    if other != tau:
                        row[f"top1 tau{other:g}"] = round(test[n, other].metrics(ours(test_pts))["top1"], 4)
                for k, (pts, pools) in stress.items():
                    row[f"top1 {k}"] = round(pools[n, tau].metrics(ours(pts))["top1"], 4)
                if truth is not None:
                    real = float(entry_scores(real_pts, pk)[0])
                    row["real pts"] = int(real)
                    row["real beaten"] = round(float((real_opp[tau] < real).mean() + (real_opp[tau] == real).mean() / 2), 3)
                rows.append(row)
                if tag != "max exp pts" or (n, tau) == (SIZES[0], TAUS[0]):
                    print(f"  pool {n:3d} tau {tau:g} {tag:12s} {label(pk)}", flush=True)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
