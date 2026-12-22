"""Pool brackets for a season with public picks (2025, 2026).

    python -m src.pool.run_bracket [--season S] [--pairwise PATH]
        [--first-four ID,ID,ID,ID] [--public-picks PATH] [--out-dir DIR]

Defaults: config's predict_season and its forecast, output/forecast_S/
pairwise.csv, whose manifest is checked. Before the results are in, give the
First Four winners' TeamIDs and that season's public picks. For a backtest on
the LOSO frame: --season 2025 --pairwise output/pairwise_v8.csv.

For each pool size, the bracket that maximizes P(first), P(top 3) and the
share of entrants beaten, chosen on one set of simulations and reported on
an independent one, next to the chalk bracket. Then each bracket's score in
the real tournament and where that would have placed it in pools of
simulated public entrants. Every bracket is written in full, 63 picks, to
output/pool_S/bracket_<pool size>_<goal>.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from dataclasses import replace

import numpy as np
import pandas as pd

from src.bracket.slots import load_season_bracket, pairwise_prob_fn, slot_round
from src.config import data_path, predict_season, round_scoring
from src.ingest.raw import load_tourney_results
from src.manifest import read_manifest
from src.models.stage1 import STAGE1_SEEDS, TUNE_TRIALS
from src.pool.bracket_pool import Pool, candidates, improve, scores, slot_points
from src.pool.entry import bracket_sheet, region_names, write_entries
from src.pool.field import Field, build_field
from src.pool.public import fit_strengths, load_public_picks, sample_brackets, shares

SIZES = (25, 50, 100, 200)
GOALS = ("top1", "top3", "beaten")
N_SIMS = 10_000      # tournaments per simulation set
N_OPPONENTS = 5_000  # public brackets per set, drawn into each pool
STRESS = (0.8, 1.25)  # the truth less and more confident than the model (logit scale)


def first_four_winners(bracket, results: pd.DataFrame, given=None) -> dict[str, int]:
    """Winner TeamID of each First Four slot: from `given` (winner TeamIDs, for
    a season whose results are not in the bundle yet) or from `results`."""
    ff = [(slot, bracket.seed_to_team[strong], bracket.seed_to_team[weak])
          for slot, strong, weak in bracket.games if slot_round(slot) == 0]
    if given is not None:
        given = [int(t) for t in given]
        out = {slot: t for slot, a, b in ff for t in given if t in (a, b)}
        unknown = set(given) - set(out.values())
        if unknown or len(out) != len(ff) or len(given) != len(ff):
            raise ValueError(f"--first-four needs one winner per First Four game "
                             f"{[(slot, a, b) for slot, a, b in ff]}, got {given}")
        return out
    r = results[results.Season == bracket.season]
    played = {frozenset((w, l)): w for w, l in zip(r.WTeamID, r.LTeamID)}
    out = {}
    for slot, a, b in ff:
        pair = frozenset((a, b))
        if pair not in played:
            raise ValueError(f"First Four {slot} of {bracket.season} has no result; "
                             "pass its winner with --first-four")
        out[slot] = played[pair]
    return out


def add_inputs(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--season", type=int, default=None, help="default: config's predict_season")
    ap.add_argument("--pairwise", default=None,
                    help="season,team_a,team_b,p_a_wins (default: output/forecast_S/pairwise.csv)")
    ap.add_argument("--first-four", default=None,
                    help="comma-separated TeamIDs of the First Four winners (default: from results)")
    ap.add_argument("--public-picks", default=None,
                    help="public pick shares in the Public Picks.csv format (default: data.public_picks)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=None, help="default: output/pool_S")


def load_inputs(args):
    """(results, bracket, field, public pick shares) for the parsed arguments;
    fills in their defaults, and args.forecast with the forecast's manifest.

    The default forecast must be a production one: made by today's model with
    its full seeds and tuning. A file named with --pairwise only gets a warning."""
    default = args.pairwise is None
    args.season = args.season or predict_season()
    args.pairwise = Path(args.pairwise or f"output/forecast_{args.season}/pairwise.csv")
    args.out_dir = Path(args.out_dir or f"output/pool_{args.season}")
    if not args.pairwise.exists():
        raise FileNotFoundError(f"{args.pairwise}: run python -m src.predict_season --season {args.season}, "
                                "or give --pairwise")
    manifest = read_manifest(args.pairwise, args.season)
    if manifest:
        print(f"forecast {args.pairwise}: model {manifest['model']}, commit {manifest['commit'][:9]}, "
              f"made {manifest['created']}")
        for name, why in manifest["input_problems"].items():
            print(f"  WARNING made with {name}: {why}")
    doubt = None
    if not manifest:
        doubt = "has no manifest: model version and data dates unknown"
    elif manifest["seeds"] != STAGE1_SEEDS or manifest["tune_trials"] != TUNE_TRIALS:
        doubt = f"is a reduced run (seeds {manifest['seeds']}, {manifest['tune_trials']} tuning trials)"
    if doubt and default:
        raise ValueError(f"{args.pairwise} {doubt}; rerun python -m src.predict_season --season {args.season}, "
                         "or name the file with --pairwise to use it anyway")
    if doubt:
        print(f"WARNING {args.pairwise} {doubt}")
    args.forecast = manifest
    results = load_tourney_results()
    bracket = load_season_bracket(args.season)
    p = pairwise_prob_fn(pd.read_csv(args.pairwise), args.season)
    given = args.first_four.split(",") if args.first_four else None
    field = build_field(bracket, p, first_four_winners(bracket, results, given))
    q = shares(field, load_public_picks(args.season, Path(args.public_picks) if args.public_picks else None))
    return results, bracket, field, q


def actual_bracket(field: Field, results: pd.DataFrame) -> np.ndarray | None:
    """The real winners of the 63 games, or None if the tournament is not over."""
    r = results[results.Season == field.season]
    played = {frozenset((w, l)): w for w, l in zip(r.WTeamID, r.LTeamID)}
    idx, out = field.index, np.empty(len(field.slots), dtype=np.int16)
    for j in range(len(field.slots)):
        a = field.left[j] if field.left_team[j] else out[field.left[j]]
        b = field.right[j] if field.right_team[j] else out[field.right[j]]
        w = played.get(frozenset((int(field.teams[a]), int(field.teams[b]))))
        if w is None:
            return None
        out[j] = idx[w]
    return out


def simulation_set(field, q, points, rng):
    winners = field.simulate(N_SIMS, rng)
    opp = scores(sample_brackets(field, q, N_OPPONENTS, rng), winners, points)
    return winners, {n: Pool.build(opp, n, rng) for n in SIZES}


def tempered(field: Field, k: float) -> Field:
    p = np.clip(field.prob, 1e-9, 1 - 1e-9)
    return replace(field, prob=1 / (1 + np.exp(-k * np.log(p / (1 - p)))))


def describe(field: Field, bracket: np.ndarray, names, seeds) -> str:
    t = lambda i: f"{names[int(field.teams[i])]} ({seeds[int(field.teams[i])]})"
    final = len(field.slots) - 1
    f4 = [bracket[j] for j in np.flatnonzero(field.rounds == 4)]
    a, b = field.sides(bracket)
    other = np.where(bracket == a, b, a)
    upsets = [t(bracket[j]) for j in np.flatnonzero(field.rounds <= 3)
              if field.prob[bracket[j], other[j]] < 0.5]
    return (f"champion {t(bracket[final])} over {t(other[final])}; F4 {', '.join(t(i) for i in f4)}"
            + (f"; early upsets {', '.join(upsets)}" if upsets else ""))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_inputs(ap)
    args = ap.parse_args(argv)

    results, bracket, field, shares_ = load_inputs(args)
    q = fit_strengths(field, shares_)
    points = slot_points(field, round_scoring())
    names = pd.read_csv(data_path("mania_dir") / "MTeams.csv").set_index("TeamID")["TeamName"]
    seeds = {t: s[1:3] for t, s in bracket.team_to_seed.items()}

    rng = np.random.default_rng(args.seed)
    search_w, search = simulation_set(field, q, points, rng)
    test_w, test = simulation_set(field, q, points, rng)
    stress = {k: simulation_set(tempered(field, k), q, points, rng) for k in STRESS}
    cands = candidates(field, search_w)
    cand_brackets = np.stack([field.fill(f) for f in cands])
    cand_scores = scores(cand_brackets, search_w, points)
    print(f"{args.season}: {len(cands)} candidates; pool sizes {SIZES}; {N_SIMS} tournaments per set", flush=True)

    truth = actual_bracket(field, results)
    if truth is not None:
        real_opp = scores(sample_brackets(field, q, N_OPPONENTS, rng), truth[None], points)[0]

    chalk = field.fill()
    regions = region_names(args.season)
    rows, sheets = [], {}
    for n in SIZES:
        chosen = {"chalk": chalk}
        for goal in GOALS:
            judge_s = lambda s: search[n].metrics(s)[goal]
            i = int(np.argmax([judge_s(cand_scores[:, k]) for k in range(len(cands))]))
            _, best, _ = improve(field, cands[i], lambda b: judge_s(scores(b, search_w, points)))
            chosen[f"best {goal}"] = best
        for tag, b in chosen.items():
            m = test[n].metrics(scores(b, test_w, points))
            row = {"pool": n, "bracket": tag, **{k: round(v, 4) for k, v in m.items()},
                   "exp pts": round(float(scores(b, test_w, points).mean()), 1)}
            for k, (w, pools) in stress.items():
                row[f"top1 if x{k}"] = round(pools[n].metrics(scores(b, w, points))["top1"], 4)
            if truth is not None:
                real = int(scores(b, truth[None], points)[0])
                row["real pts"] = real
                row["real beaten"] = round(float((real_opp < real).mean() + (real_opp == real).mean() / 2), 3)
            rows.append(row)
            name = "chalk" if tag == "chalk" else f"{n}_{tag.split()[-1]}"
            sheets[f"bracket_{name}"] = bracket_sheet(field, b, names, bracket.team_to_seed, regions)
            if n == SIZES[0] or tag != "chalk":
                print(f"  pool {n:3d} {tag:12s} {describe(field, b, names, seeds)}", flush=True)
    print(pd.DataFrame(rows).to_string(index=False))
    write_entries(args.out_dir, "bracket", sheets, vars(args))
    print(f"every pick of each bracket: {args.out_dir}/bracket_*.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
