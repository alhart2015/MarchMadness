"""The pick-10 entry for a season with public picks (2025, 2026).

    python -m src.pool.run_pick10 [--season S] [--entrants N] [--pairwise ...] [--first-four ...]
    (inputs as in src.pool.run_bracket; pool size and payouts from pools.pick10 in config.yaml)

The 10 teams with the most expected winnings, next to those for P(first),
P(top 3) and the most expected points. Independent searches propose
finalists; each goal takes the best of all of them on fresh simulations, and
the table reports on yet another set. Opponents value teams halfway between
the public and the model, which fits real past entries best
(docs/notes/2026-12-24-pick10-real-entries.md). Each pick is also scored
against opponents who follow only the public or only the model, under a truth
less or more confident than the model, in tournaments drawn from the public's
own beliefs, and in the real tournament.
The picks are written to output/pool_S/pick10.csv.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.config import data_path, pool_config
from src.pool.bracket_pool import Pool, choose, reach
from src.pool.entry import write_entries
from src.pool.field import Field
from src.pool.pick10 import (Rules, best_expected, entry_scores, expected_value, local_search,
                             sample_entries, team_points, team_seeds)
from src.pool.public import fit_strengths, sample_brackets
from src.pool.run_bracket import actual_bracket, add_inputs, load_inputs, tempered

# How opponents value a team: (weight on the public's expected points, the rest
# on the model's; softmax temperature in points). The first is the one played for.
OPPONENTS = {"half": (0.5, 2.0), "public": (1.0, 2.0), "model": (0.0, 2.0)}
GOALS = ("winnings", "top1", "top3")
N_SIMS = 10_000      # tournaments per block of simulations
N_OPPONENTS = 5_000  # entries per block and kind, the crowd opponents come from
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


def simulation_set(field, seeds, crowds, rules, n, rng, blocks: int = 1, draw=None):
    """Team points in blocks * N_SIMS tournaments (drawn from `field`, or by
    draw(n, rng) if given), and a pool of n for each kind of opponent in
    `crowds` (name -> (team values, tau)); every block has its own crowds."""
    draw = draw or field.simulate

    def block(r):
        pts = team_points(draw(N_SIMS, r), seeds, rules)
        return pts, {k: Pool.build(totals(pts, sample_entries(value, seeds, N_OPPONENTS, tau, r, rules)), n)
                     for k, (value, tau) in crowds.items()}
    with ThreadPoolExecutor(THREADS) as ex:
        pts, pools = zip(*ex.map(block, rng.spawn(blocks)))
    return np.concatenate(pts), {k: Pool.join([p[k] for p in pools]) for k in crowds}


def choose_picks(field, seeds, crowd, rules, n, goals: dict, starts, rng) -> dict[str, np.ndarray]:
    """The pick for each goal (name -> what Pool.values takes) in a pool of n
    against one kind of opponent (team values, tau). Every search starts from
    each of `starts`; all finalists compete for each goal."""
    simulate = lambda r, blocks=1: simulation_set(field, seeds, {"": crowd}, rules, n, r, blocks)
    sets = [simulate(r) for r in rng.spawn(N_SEARCHES)]

    def search(job):
        (pts, pools), goal, start = job
        mean = pools[""].judge(goal)
        return local_search(start, lambda pk: float(mean(totals(pts, pk))), seeds, rules)[0]
    with ThreadPoolExecutor(THREADS) as ex:
        found = list(ex.map(search, [(s, g, start) for s in sets for g in goals.values() for start in starts]))
    final = np.unique(np.stack([np.sort(p) for p in [*starts, *found]]), axis=0)
    pts, pools = simulate(rng, JUDGE_BLOCKS)
    ours = totals(pts, final)
    return {name: final[choose(pools[""].values(ours, g))] for name, g in goals.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_inputs(ap)
    ap.add_argument("--entrants", type=int, default=None, help="us included (default: pools.pick10.entrants)")
    args = ap.parse_args(argv)
    pool = pool_config("pick10")
    n = args.entrants = pool["entrants"] if args.entrants is None else args.entrants
    payouts = args.payouts = tuple(pool["payouts"])
    if n < len(payouts):
        raise ValueError(f"--entrants {n}: fewer than the {len(payouts)} paid places")
    goals = {g: payouts if g == "winnings" else g for g in GOALS}

    rules = Rules()
    results, bracket, field, q = load_inputs(args)
    seeds = team_seeds(field, bracket)
    names = pd.read_csv(data_path("mania_dir") / "MTeams.csv").set_index("TeamID")["TeamName"]
    in_order = lambda pick: sorted(pick, key=lambda i: (seeds[i], i))
    label = lambda pick: ", ".join(f"{names[int(field.teams[i])]} ({seeds[i]})" for i in in_order(pick))

    rng = np.random.default_rng(args.seed)
    public_value = expected_value(q, seeds, rules)
    model_value = expected_value(reach_table(field, field.simulate(JUDGE_BLOCKS * N_SIMS, rng)), seeds, rules)
    crowds = {k: (w * public_value + (1 - w) * model_value, tau) for k, (w, tau) in OPPONENTS.items()}
    main_crowd = next(iter(crowds))

    simulate = lambda f=field, **kw: simulation_set(f, seeds, crowds, rules, n, rng, JUDGE_BLOCKS, **kw)
    test_pts, test = simulate()
    stress = {f"x{k}": simulate(tempered(field, k)) for k in STRESS}
    # The public right: tournaments drawn from the public's own bracket beliefs.
    strengths = fit_strengths(field, q)
    stress["public right"] = simulate(draw=lambda m, r: sample_brackets(field, strengths, m, r))

    ev_pick, crowd_pick = (best_expected(v, seeds, rules) for v in (model_value, public_value))
    print(f"{args.season}: {n} entrants, payouts {payouts}; {N_SEARCHES} searches of {N_SIMS} "
          f"tournaments; chosen, then reported, on {JUDGE_BLOCKS * N_SIMS} fresh ones")
    top = np.argsort(-(model_value - public_value))
    print("  model minus public expected points, top and bottom 5: "
          + "; ".join(f"{names[int(field.teams[i])]} ({seeds[i]}) {model_value[i] - public_value[i]:+.1f}"
                      for i in np.r_[top[:5], top[-5:]]), flush=True)

    truth = actual_bracket(field, results)
    if truth is not None:
        value, tau = crowds[main_crowd]
        real_pts = team_points(truth[None], seeds, rules)
        real_opp = totals(real_pts, sample_entries(value, seeds, N_OPPONENTS, tau, rng, rules))[0]

    chosen = choose_picks(field, seeds, crowds[main_crowd], rules, n, goals, (ev_pick, crowd_pick), rng)
    chosen = {f"best {g}": pk for g, pk in chosen.items()} | {"max exp pts": ev_pick}
    rows, entries = [], []
    for tag, pk in chosen.items():
        ours = totals(test_pts, pk)
        won = lambda p, s: round(float(p.values(s, payouts).mean()), 1)
        row = {"pick": tag, "winnings": won(test[main_crowd], ours),
               **{k: round(v, 4) for k, v in test[main_crowd].metrics(ours, ("top1", "top3")).items()},
               "exp pts": round(float(ours.mean()), 1)}
        row |= {f"winnings vs {k}": won(test[k], ours) for k in crowds if k != main_crowd}
        row |= {f"winnings {k}": won(pools[main_crowd], totals(pts, pk)) for k, (pts, pools) in stress.items()}
        if truth is not None:
            real = int(totals(real_pts, pk)[0])
            row |= {"real pts": real,
                    "real beaten": round(float((real_opp < real).mean() + (real_opp == real).mean() / 2), 3)}
        rows.append(row)
        entries += [{"pick": tag, "seed": seeds[i], "team": names[int(field.teams[i])]} for i in in_order(pk)]
        print(f"  {tag:13s} {label(pk)}", flush=True)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"{'PROVISIONAL, do not enter' if args.provisional else 'ENTER'}: {label(chosen['best winnings'])}")
    write_entries(args.out_dir, "pick10", {"pick10": pd.DataFrame(entries)}, vars(args))
    print(f"every pick: {args.out_dir}/pick10.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
