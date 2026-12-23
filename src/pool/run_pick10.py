"""Pick-10 pool entries for a season with public picks (2025, 2026).

    python -m src.pool.run_pick10 [--season S] [--pairwise ...] [--first-four ...] [--public-picks ...]
    (inputs as in src.pool.run_bracket)

For each pool size and opponent temperature, the 10 teams that maximize
P(first), P(top 3) and the share of entrants beaten, next to the pick with the
most expected points. Independent searches propose finalists; each goal takes
the best of all of them on fresh simulations, and the table reports on yet
another set. Each chosen pick is also scored against opponents of
the other temperatures and under a truth less or more confident than the
model, or in tournaments drawn from the public's own beliefs (the public
right where it disagrees with the model), and in the real tournament.
The picks are written to output/pool_S/pick10.csv.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from src.config import data_path
from src.pool.bracket_pool import Pool, choose, reach
from src.pool.entry import write_entries
from src.pool.field import Field
from src.pool.pick10 import (Rules, best_expected, entry_scores, expected_value, local_search,
                             sample_entries, team_points, team_seeds)
from src.pool.public import fit_strengths, sample_brackets
from src.pool.run_bracket import actual_bracket, add_inputs, load_inputs, tempered

SIZES = (25, 50, 100, 200)
TAUS = (1.0, 2.0, 4.0)   # opponent temperature, points: a guess, so several
GOALS = ("top1", "top3", "beaten")
N_SIMS = 10_000      # tournaments per block of simulations
N_OPPONENTS = 5_000  # entries per block and tau, the crowd opponents come from
N_SEARCHES = 3       # independent searches, one block each
JUDGE_BLOCKS = 10    # blocks to choose among finalists, and as many to report
THREADS = 8
STRESS = (0.8, 1.25)


def reach_table(field: Field, winners: np.ndarray) -> np.ndarray:
    out = np.zeros((len(field.teams), 7))
    for r in range(1, 7):
        out[:, r] = reach(winners, field, r)
    return out


def totals(points: np.ndarray, picks: np.ndarray) -> np.ndarray:
    return np.rint(entry_scores(points, picks)).astype(np.int32)


def simulation_set(field, seeds, public_value, rules, rng, blocks: int = 1, draw=None):
    """Team points in blocks * N_SIMS tournaments (drawn from `field`, or by
    draw(n, rng) if given), and pools for every (size, tau); every block has
    its own crowds."""
    draw = draw or field.simulate

    def block(r):
        pts = team_points(draw(N_SIMS, r), seeds, rules)
        return pts, [Pool.build(totals(pts, sample_entries(public_value, seeds, N_OPPONENTS, tau, r, rules)), SIZES[0])
                     for tau in TAUS]
    with ThreadPoolExecutor(THREADS) as ex:
        pts, pools = zip(*ex.map(block, rng.spawn(blocks)))
    joined = {tau: Pool.join([p[i] for p in pools]) for i, tau in enumerate(TAUS)}
    return np.concatenate(pts), {(n, tau): replace(joined[tau], n=n) for n in SIZES for tau in TAUS}


def choose_picks(field, seeds, public_value, rules, starts, rng) -> dict[tuple, np.ndarray]:
    """The pick for every (pool size, tau, goal). Every search starts from each
    of `starts`; all finalists compete for each goal."""
    sets = [simulation_set(field, seeds, public_value, rules, r) for r in rng.spawn(N_SEARCHES)]
    keys = [(n, tau, goal) for n in SIZES for tau in TAUS for goal in GOALS]

    def search(job):
        (pts, pools), (n, tau, goal), start = job
        mean = pools[n, tau].judge(goal)
        return local_search(start, lambda pk: float(mean(totals(pts, pk))), seeds, rules)[0]
    with ThreadPoolExecutor(THREADS) as ex:
        found = list(ex.map(search, [(s, k, start) for s in sets for k in keys for start in starts]))
    final = np.unique(np.stack([np.sort(p) for p in [*starts, *found]]), axis=0)
    pts, pools = simulation_set(field, seeds, public_value, rules, rng, JUDGE_BLOCKS)
    ours = totals(pts, final)
    return {(n, tau, goal): final[choose(pools[n, tau].values(ours, goal))] for n, tau, goal in keys}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_inputs(ap)
    args = ap.parse_args(argv)

    rules = Rules()
    results, bracket, field, q = load_inputs(args)
    seeds = team_seeds(field, bracket)
    public_value = expected_value(q, seeds, rules)
    names = pd.read_csv(data_path("mania_dir") / "MTeams.csv").set_index("TeamID")["TeamName"]
    label = lambda pick: ", ".join(f"{names[int(field.teams[i])]} ({seeds[i]})"
                                   for i in sorted(pick, key=lambda i: (seeds[i], i)))

    rng = np.random.default_rng(args.seed)
    test_pts, test = simulation_set(field, seeds, public_value, rules, rng, JUDGE_BLOCKS)
    stress = {f"x{k}": simulation_set(tempered(field, k), seeds, public_value, rules, rng, JUDGE_BLOCKS)
              for k in STRESS}
    # The public right: tournaments drawn from the public's own bracket beliefs.
    strengths = fit_strengths(field, q)
    stress["public"] = simulation_set(field, seeds, public_value, rules, rng, JUDGE_BLOCKS,
                                      draw=lambda n, r: sample_brackets(field, strengths, n, r))
    model_value = expected_value(reach_table(field, field.simulate(N_SIMS, rng)), seeds, rules)

    ev_pick = best_expected(model_value, seeds, rules)
    crowd_pick = best_expected(public_value, seeds, rules)
    print(f"{args.season}: pool sizes {SIZES}; opponent tau {TAUS}; {N_SEARCHES} searches of {N_SIMS} "
          f"tournaments; chosen, then reported, on {JUDGE_BLOCKS * N_SIMS} fresh ones")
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

    best = choose_picks(field, seeds, public_value, rules, (ev_pick, crowd_pick), rng)
    rows, entries = [], []
    for n in SIZES:
        for tau in TAUS:
            chosen = {"max exp pts": ev_pick}
            chosen |= {f"best {goal}": best[n, tau, goal] for goal in GOALS}
            for tag, pk in chosen.items():
                ours = lambda pts: totals(pts, pk)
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
                entries += [{"pool": n, "tau": tau, "pick": tag, "seed": seeds[i], "team": names[int(field.teams[i])]}
                            for i in sorted(pk, key=lambda i: (seeds[i], i))]
                if tag != "max exp pts" or (n, tau) == (SIZES[0], TAUS[0]):
                    print(f"  pool {n:3d} tau {tau:g} {tag:12s} {label(pk)}", flush=True)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False))
    write_entries(args.out_dir, "pick10", {"pick10": pd.DataFrame(entries)}, vars(args))
    print(f"every pick: {args.out_dir}/pick10.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
