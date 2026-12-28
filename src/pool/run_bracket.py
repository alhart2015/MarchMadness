"""Pool brackets for a season with public picks (2025, 2026).

    python -m src.pool.run_bracket [--season S] [--pairwise PATH]
        [--first-four WINNER,WINNER,...] [--public-picks PATH] [--provisional] [--out-dir DIR]

Defaults: config's predict_season and its forecast, output/forecast_S/
pairwise.csv, whose manifest is checked. Before the results are in, give the
opening-round winners and that season's public picks, or --provisional while
either is unknown (docs/selection-sunday.md). For a backtest on
the LOSO frame: --season 2025 --pairwise output/pairwise_v8.csv.

For each pool size, the bracket that maximizes P(first), P(top 3) and the
share of entrants beaten, next to the chalk bracket. Independent searches
propose finalists for every size and goal; each goal takes the best of all of
them on fresh simulations (near-ties go to the likelier champion), and the table reports on yet another set. Then each bracket's score in
the real tournament and where that would have placed it in pools of
simulated public entrants. Every bracket is written in full, 63 picks, to
output/pool_S/bracket_<pool size>_<goal>.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from src.bracket.slots import load_season_bracket, pairwise_prob_fn, slot_round
from src.config import data_path, predict_season, round_scoring
from src.ingest.raw import load_tourney_results
from src.manifest import read_manifest
from src.models.stage1 import STAGE1_SEEDS, TUNE_TRIALS
from src.pool import standin
from src.pool.bracket_pool import Pool, candidates, choose, improve, reach, scores, slot_points
from src.pool.entry import bracket_sheet, region_names, write_entries
from src.pool.field import Field, build_field
from src.pool.pick10 import team_seeds
from src.pool.public import (check_typing, credit_opening_winners, fit_strengths, load_public_picks, sample_brackets,
                             shares, team_names, team_resolver)

SIZES = (25, 50, 100, 200)
GOALS = ("top1", "top3", "beaten")
N_SIMS = 10_000      # tournaments per block of simulations
N_OPPONENTS = 5_000  # public brackets per block, the crowd opponents come from
N_SEARCHES = 3       # independent searches, one block each
N_CHAMPIONS = 3      # champions each search refines, per size and goal
JUDGE_BLOCKS = 20    # blocks to choose among finalists, and as many to report
THREADS = 8          # numpy releases the GIL; a block needs about 0.5 GB
STRESS = (0.8, 1.25)  # the truth less and more confident than the model (logit scale)


def opening_games(bracket) -> list[tuple[str, int, int]]:
    """(slot, team, team) of every game before the round of 64: the First Four
    (4 games), from 2027 the Opening Round (12)."""
    return [(slot, bracket.seed_to_team[strong], bracket.seed_to_team[weak])
            for slot, strong, weak in bracket.games if slot_round(slot) == 0]


def first_four_winners(bracket, results: pd.DataFrame, given=None, favorite=None) -> dict[str, int]:
    """Winner TeamID of each opening-round slot: from `given` (winner TeamIDs, for
    a season whose results are not in the bundle yet) or from `results`. With
    `favorite` (a, b) -> TeamID, games neither covers take that team: provisional."""
    ff = opening_games(bracket)
    given = [int(t) for t in given or []]
    out = {slot: t for slot, a, b in ff for t in given if t in (a, b)}
    if set(given) - set(out.values()) or len(out) != len(given) or (given and favorite is None and len(out) != len(ff)):
        name = team_names()
        raise ValueError("--first-four needs one winner per First Four game: "
                         + "; ".join(f"{name[a]} or {name[b]}" for _, a, b in ff)
                         + f". Got {', '.join(name.get(t, str(t)) for t in given)}")
    r = results[results.Season == bracket.season]
    played = {frozenset((w, l)): w for w, l in zip(r.WTeamID, r.LTeamID)}
    for slot, a, b in ff:
        if slot in out:
            continue
        if frozenset((a, b)) in played:
            out[slot] = played[frozenset((a, b))]
        elif favorite is not None:
            out[slot] = favorite(a, b)
        else:
            name = team_names()
            raise ValueError(f"{bracket.season} opening-round game {name[a]} v {name[b]} has no result; "
                             "pass its winner with --first-four, or use --provisional")
    return {slot: out[slot] for slot, _, _ in ff}


def add_inputs(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--season", type=int, default=None, help="default: config's predict_season")
    ap.add_argument("--pairwise", default=None,
                    help="season,team_a,team_b,p_a_wins (default: output/forecast_S/pairwise.csv)")
    ap.add_argument("--first-four", default=None,
                    help="comma-separated winners of the opening-round games, names or TeamIDs (default: from results)")
    ap.add_argument("--provisional", action="store_true",
                    help="before the opening round is over: the model's favorite wins each game without a "
                         "winner yet, and a stand-in replaces missing public picks. Not for entering")
    ap.add_argument("--public-picks", default=None,
                    help="public pick shares in the Public Picks.csv format (default: data.public_picks), or "
                         "'stand-in' if there are none (src.pool.standin)")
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
    args.out_dir = Path(args.out_dir or f"output/pool_{args.season}{'_provisional' if args.provisional else ''}")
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
    given = args.first_four.split(",") if args.first_four else []
    named = team_resolver().resolve_all([g for g in given if not g.strip().isdigit()])
    given = [int(g) if g.strip().isdigit() else named[g] for g in given]
    winners = first_four_winners(bracket, results, given) if not args.provisional else first_four_winners(
        bracket, results, given, lambda a, b: a if p(a, b) >= 0.5 else b)
    args.opening_winners = winners
    field = build_field(bracket, p, winners)
    q, args.public_source = public_shares(args, bracket, field, results)
    if args.provisional:
        print("PROVISIONAL -- do not enter: opening-round winners assumed where not known yet")
    print(f"public picks: {args.public_source}")
    return results, bracket, field, q


def public_shares(args, bracket, field: Field, results) -> tuple[np.ndarray, str]:
    """(shares, where they came from)."""
    if args.public_picks != "stand-in":
        path = Path(args.public_picks) if args.public_picks else data_path("public_picks")
        listed = path.exists() and (pd.read_csv(path)["YEAR"] == args.season).any()
        if listed or args.public_picks or not args.provisional:
            picks = load_public_picks(args.season, path)
            picks = credit_opening_winners(picks, opening_games(bracket), args.opening_winners)
            q = shares(field, picks, args.opening_winners.values())
            check_typing(field, q, team_seeds(field, bracket))
            return q, str(path)
    known = []
    for s in standin.PUBLIC_SEASONS:
        if s == args.season:
            continue
        b = load_season_bracket(s)
        # the fit reads seeds, ranks and picks, not game probabilities
        f = build_field(b, lambda x, y: 0.5, first_four_winners(b, results))
        known.append((f, team_seeds(f, b)))
    return (standin.standin_shares(field, team_seeds(field, bracket), known),
            "STAND-IN from seed, KenPom and AP rank; real shares are better")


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


def simulation_set(field, q, points, rng, blocks: int = 1):
    """Winners of blocks * N_SIMS tournaments, and the pool of each size over
    them; every block has its own crowd of public brackets."""
    def block(r):
        winners = field.simulate(N_SIMS, r)
        opp = scores(sample_brackets(field, q, N_OPPONENTS, r), winners, points)
        return winners, Pool.build(opp, SIZES[0])
    with ThreadPoolExecutor(THREADS) as ex:
        winners, pools = zip(*ex.map(block, rng.spawn(blocks)))
    pool = Pool.join(list(pools))
    return np.concatenate(winners), {n: replace(pool, n=n) for n in SIZES}


def finalists(field: Field, winners: np.ndarray, pools: dict[int, Pool], points: np.ndarray) -> np.ndarray:
    """Brackets one search proposes: for every size and goal, the best
    candidate of each of its N_CHAMPIONS best champions, with upsets added."""
    cands = candidates(field, winners)
    cand_scores = scores(np.stack([field.fill(f) for f in cands]), winners, points)
    champ = np.array([max(f, key=f.get) for f in cands])

    def refine(job):
        n, goal = job
        mean = pools[n].judge(goal)
        judge = lambda b: float(mean(scores(b, winners, points)))
        value = np.concatenate([mean(cand_scores[:, lo:lo + 128]) for lo in range(0, len(cands), 128)])
        order = np.argsort(-value)
        _, first = np.unique(champ[order], return_index=True)
        return [improve(field, cands[i], judge)[1] for i in order[np.sort(first)[:N_CHAMPIONS]]]
    with ThreadPoolExecutor(THREADS) as ex:
        return np.concatenate([np.stack(b) for b in ex.map(refine, [(n, g) for n in SIZES for g in GOALS])])


def choose_brackets(field: Field, q, points, rng) -> dict[tuple[int, str], np.ndarray]:
    """The bracket for every (pool size, goal). All finalists compete for each,
    so a bracket found for another goal or size wins if it is better."""
    sets = [simulation_set(field, q, points, r) for r in rng.spawn(N_SEARCHES)]
    chalk = field.fill()
    final = np.unique(np.concatenate([chalk[None]] + [finalists(field, w, p, points) for w, p in sets]), axis=0)
    base = int(np.flatnonzero((final == chalk).all(1))[0])
    winners, pools = simulation_set(field, q, points, rng, JUDGE_BLOCKS)
    ours = scores(final, winners, points)
    title = reach(winners, field, 6)[final[:, -1]]
    return {(n, g): final[choose(pools[n].values(ours, g), title, base)] for n in SIZES for g in GOALS}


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
    best = choose_brackets(field, q, points, rng)
    test_w, test = simulation_set(field, q, points, rng, JUDGE_BLOCKS)
    stress = {k: simulation_set(tempered(field, k), q, points, rng, JUDGE_BLOCKS) for k in STRESS}
    print(f"{args.season}: pool sizes {SIZES}; {N_SEARCHES} searches of {N_SIMS} tournaments; "
          f"chosen, then reported, on {JUDGE_BLOCKS * N_SIMS} fresh ones", flush=True)

    title = reach(test_w, field, 6)
    print("title odds, model / public (compare with a sportsbook before entering): " + "; ".join(
        f"{names[int(field.teams[i])]} {title[i]:.0%} / {shares_[i, 6]:.0%}" for i in np.argsort(-title)[:8]))

    truth = actual_bracket(field, results)
    if truth is not None:
        real_opp = scores(sample_brackets(field, q, N_OPPONENTS, rng), truth[None], points)[0]

    chalk = field.fill()
    regions = region_names(args.season)
    rows, sheets = [], {}
    for n in SIZES:
        chosen = {"chalk": chalk}
        chosen |= {f"best {goal}": best[n, goal] for goal in GOALS}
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
