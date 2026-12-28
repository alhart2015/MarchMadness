"""Export one season's forecast for a web page: every possible matchup with
its win probability, margin and the reasons behind it.

Retrains production as a forecast of the season would (tournaments before it
only), checks the result against output/pairwise_v8.csv, splits every matchup's
prediction into factors (src.explain), and writes one JSON file:

  meta      season, model, what the numbers mean, the record on played games
  teams     seed, region, stats and chances to reach each round
  games     the tournament as played, with the forecast for each game
  bracket   the favorite in every slot
  matchups  every pair of teams: p (the favorite's), margin, why, reasons, and
            but, the best argument for the underdog (null if there is none)

Reasons are the factors that moved the model most toward the favorite, each
with a stat that agrees; a factor whose stats do not agree is listed as unnamed. Every
published stat is computed here from game results, lines and public rankings;
KenPom and Barttorvik numbers are used by the model but never published.

--reuse rewrites the text from the saved factors without training (seconds).

Usage:
    python -m src.export_site                # the last season played, ~6 min
    python -m src.export_site --reuse
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.bracket.slots import ROUND_NAMES, SeasonBracket, load_season_bracket, pairwise_prob_fn, slot_round
from src.config import data_path
from src.explain import FACTORS, blend_shares, od_values, sequence_values, tabular_factors, tabular_values
from src.ingest.raw import load_raw_data, load_tourney_results
from src.manifest import git_commit
from src.models.stage1 import MODEL_VERSION, STAGE1_SEEDS, WEIGHTS, load_params_by_season, v5_model
from src.pool.entry import region_names

CANONICAL = Path("output/pairwise_v8.csv")
PARAMS = Path("output/v8_loso_params_by_season.json")
MAX_DRIFT = 0.005    # allowed gap to CANONICAL, in probability
MIN_SHARE = 0.05     # of the shares on its side, for a factor to be named
BIG_SHARE = 0.2      # a factor this large is named even if the teams' stats are close
N_REASONS = 3
LABELS = {"rankings": "Computer rankings", "results": "Results", "offense": "Offense", "defense": "Defense",
          "schedule": "Schedule", "market": "Betting lines", "form": "Recent form", "roster": "Roster",
          "coach": "Coach", "other": "Pace and rest"}


# MTeams.csv spellings that read badly on a page; "X St" becomes "X State".
NAMES = {"Cal Baptist": "California Baptist", "Connecticut": "UConn", "Kennesaw": "Kennesaw State", "LIU Brooklyn": "LIU",
         "McNeese St": "McNeese", "Miami FL": "Miami (FL)", "Miami OH": "Miami (OH)", "N Dakota St": "North Dakota State",
         "Queens NC": "Queens", "St John's": "St. John's", "St Louis": "Saint Louis", "St Mary's CA": "Saint Mary's"}


def display_name(name: str) -> str:
    return NAMES.get(name) or (f"{name[:-3]} State" if name.endswith(" St") else name)


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _ranks(a, b, what):
    return f"{what} ({ordinal(int(a))} vs {ordinal(int(b))} in the country)"


# factor -> [(stat, better, smallest gap worth saying, check, clause after "they")].
# better: 1 if higher is better, -1 if lower. A gap of None is for ranks: the
# worse one must be 25% higher, as 1st vs 3rd matters and 78th vs 82nd does not.
# check: the factor's main stat, on which the team must not be worse, so that a
# raw average or a second choice never contradicts it.
FACTS = {
    "rankings": [("computer_rank", -1, None, None, lambda a, b: f"rank higher (average computer ranking {a:.0f} vs {b:.0f})")],
    "results": [("margin", 1, 1.0, None, lambda a, b: f"outscore opponents by {a - b:.1f} more points per game ({a:+.1f} vs {b:+.1f})"),
                ("win_pct", 1, 0.02, "margin", lambda a, b: f"have won more of their games ({a:.0%} vs {b:.0%})")],
    "offense": [("ppg", 1, 1.0, "offense_rank", lambda a, b: f"score {a - b:.1f} more points per game ({a:.1f} vs {b:.1f})"),
                ("offense_rank", -1, None, None, lambda a, b: _ranks(a, b, "have the better offense once opponents are accounted for"))],
    "defense": [("opp_ppg", -1, 1.0, "defense_rank", lambda a, b: f"allow {b - a:.1f} fewer points per game ({a:.1f} vs {b:.1f})"),
                ("defense_rank", -1, None, None, lambda a, b: _ranks(a, b, "have the better defense once opponents are accounted for"))],
    "schedule": [("schedule_rank", -1, None, None, lambda a, b: _ranks(a, b, "played a tougher schedule"))],
    "market": [("market_rating", 1, 0.5, None, lambda a, b: f"have been rated {a - b:.1f} points better by betting lines this season")],
    "form": [("recent_rank", -1, None, None, lambda a, b: _ranks(a, b, "have played better in recent weeks")),
             ("last10_margin", 1, 1.0, "recent_rank", lambda a, b: f"have the better margin over their last 10 games ({a:+.1f} vs {b:+.1f})")],
    "roster": [("last_season_rank", -1, None, None, lambda a, b: _ranks(a, b, "come from the stronger program last season")),
               ("returning", 1, 0.03, "last_season_rank", lambda a, b: f"bring back more of last season's players ({a:.0%} vs {b:.0%} of minutes)")],
    "coach": [("coach_wins", 1, 1, None, lambda a, b: f"have the coach with more tournament wins ({a:.0f} vs {b:.0f})")],
}


def team_stats(season: int, reg: pd.DataFrame, features: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Published stats, one row per team of `ratings` (every Division I team).

    reg: regular-season results. features: this season's rows of the stage-1
    feature matrix by TeamID (tournament teams only). ratings: Selection
    Sunday inputs of the regular-season networks by TeamID."""
    g = reg[reg["Season"] == season]
    sides = pd.concat([pd.DataFrame({"team": g[f"{me}TeamID"], "opp": g[f"{op}TeamID"], "day": g["DayNum"],
                                     "pts": g[f"{me}Score"], "allowed": g[f"{op}Score"], "won": me == "W"})
                       for me, op in ("WL", "LW")]).sort_values("day", kind="stable")
    sides["margin"] = sides["pts"] - sides["allowed"]
    net = ratings["off_eff"] - ratings["def_eff"]
    sides["opp_net"] = sides["opp"].map(net)
    by = sides.groupby("team")
    last10 = sides.groupby("team").tail(10).groupby("team")
    rank = lambda s, best: s.rank(ascending=best == "low", method="min")
    return pd.DataFrame({
        "wins": by["won"].sum(), "losses": by["won"].count() - by["won"].sum(), "win_pct": by["won"].mean(),
        "ppg": by["pts"].mean(), "opp_ppg": by["allowed"].mean(), "margin": by["margin"].mean(),
        "last10_wins": last10["won"].sum(), "last10_margin": last10["margin"].mean(),
        "computer_rank": features["massey_composite"],
        "offense_rank": rank(ratings["off_eff"], "high"), "defense_rank": rank(ratings["def_eff"], "low"),
        "schedule_rank": rank(by["opp_net"].mean(), "high"), "market_rating": ratings["vegas"],
        "recent_rank": rank(ratings["off_recent"] - ratings["def_recent"], "high"),
        "last_season_rank": rank(ratings["prior_off"] - ratings["prior_def"], "high"),
        "returning": ratings["r_kept"], "coach_wins": features["coach_career_wins"],
    }).reindex(ratings.index)


def _lead(stat, better, a, b) -> float:
    """How much better a is than b; NaN when either is missing."""
    return better * (a[stat] - b[stat])


def clause(factor: str, a: pd.Series, b: pd.Series, any_gap: bool = False) -> dict | None:
    """What team a does better than b in `factor`, or None if no stat says so.
    any_gap: a small lead is enough."""
    better_of = {f[0]: f[1] for f in FACTS.get(factor, [])}
    for stat, better, gap, check, say in FACTS.get(factor, []):
        lead = _lead(stat, better, a, b)
        if not lead > 0 or (check and not _lead(check, better_of[check], a, b) >= 0):
            continue
        if any_gap or (b[stat] >= 1.25 * a[stat] if gap is None else lead >= gap):
            return {"factor": factor, "stat": stat, "text": say(a[stat], b[stat])}
    return None


def reasons(share: pd.Series, a: pd.Series, b: pd.Series, n: int = N_REASONS) -> tuple[list[dict], list[dict]]:
    """(named, unnamed): the factors that moved the model most toward a
    (positive shares), with a stat each, and the ones passed over on the way
    because no stat agrees. weight: the factor's part of everything that
    favored a. A small lead is named only for a factor that weighs a lot."""
    up = share[share > 0].sort_values(ascending=False, kind="stable")
    total, named, unnamed = up.sum(), [], []
    for factor, s in up.items():
        weight = s / total
        if weight < MIN_SHARE or len(named) == n:
            break
        c = clause(factor, a, b) or (clause(factor, a, b, any_gap=True) if weight >= BIG_SHARE else None)
        (named if c else unnamed).append({**(c or {"factor": factor}), "weight": round(float(weight), 3)})
    return named, unnamed


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + (", and " if len(parts) > 2 else " and ") + parts[-1]


def why(fav: str, dog: str, named: list[dict], unnamed: list[dict]) -> str:
    """One sentence, and a second if the largest factor could not be named."""
    text = f"{fav} over {dog}" + (f" because they {_join([r['text'] for r in named])}." if named else ".")
    if unnamed and (not named or unnamed[0]["weight"] > named[0]["weight"]):
        text += (f" The model's largest factor was {LABELS[unnamed[0]['factor']].lower()}, "
                 "in a way no single stat here shows.")
    return text if named or unnamed else f"{fav} over {dog}, on many small edges rather than one clear reason."


def margin_sd(pairwise: pd.DataFrame, results: pd.DataFrame, before: int) -> float:
    """Points per unit of norm.ppf(p): least squares of real tournament margins
    before `before` on held-out probabilities. It turns a probability into a
    margin that always agrees with it."""
    z, m = [], []
    for season, g in results[results["Season"] < before].groupby("Season"):
        if season in set(pairwise["season"]):
            p = pairwise_prob_fn(pairwise, season)
            z += [norm.ppf(p(int(w), int(l))) for w, l in zip(g["WTeamID"], g["LTeamID"])]
            m += list(g["WScore"] - g["LScore"])
    z, m = np.array(z), np.array(m, float)
    return float(z @ m / (z @ z))


def fit_factors(season: int, params: Path = PARAMS, seeds=STAGE1_SEEDS, inputs=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(every pair of the field with p_a_wins and its factor shares, the
    networks' Selection Sunday inputs of every Division I team). inputs:
    (FeatureSet, games, sequence arrays, input names), built if not given."""
    from src.features.stage1 import build_stage1_features
    from src.models.loso import _matchup_index, fit_on_seasons
    from src.models.matchup import build_matchup_features, expand_feature_cols
    from src.models.pretrain import CONFIG, field_pairs, fit_od, input_names, load_training_games
    from src.models.sequence import SEQ_CONFIG, fit_sequence, sequence_arrays

    by_season = load_params_by_season(params.read_text())
    if season != max(by_season):
        raise ValueError(f"{params} was tuned with seasons after {season}; only {max(by_season)} can be exported")
    if inputs is None:
        fs = build_stage1_features()
        games, ratings, players = load_training_games(season)
        inputs = fs, games, sequence_arrays(games, ratings, players), input_names(ratings)
    fs, games, arr, names = inputs

    pairs = field_pairs(fs.feature_matrix[fs.feature_matrix["Season"] == season], season)
    every = np.ones(len(games), bool)
    side = {c: arr["view"].loc[list(zip(pairs["season"], pairs[c]))].to_numpy() for c in ("team_a", "team_b")}
    table = arr["table"][arr["own"]]
    od = od_values(fit_od(arr, every, seeds, CONFIG), table[side["team_a"]], table[side["team_b"]], names)
    seq = sequence_values(fit_sequence(arr, every, seeds, SEQ_CONFIG), side["team_a"], side["team_b"])

    train = {int(s) for s in fs.regular_results["Season"].unique() if s < season}
    fitted, medians = fit_on_seasons(fs, v5_model(seeds, params_by_season=by_season), train, holdout=season)
    f = fs.feature_matrix[fs.feature_matrix["Season"] == season].set_index("TeamID")[fs.feature_cols].astype(float)
    X = pd.DataFrame(build_matchup_features(f.loc[pairs["team_a"]].to_numpy(), f.loc[pairs["team_b"]].to_numpy()),
                     columns=expand_feature_cols(fs.feature_cols),
                     index=_matchup_index(pairs["season"], pairs["team_a"], pairs["team_b"])).fillna(medians)
    groups = tabular_factors(fs.feature_cols)
    parts = [(list(groups), tabular_values(m, X, groups)) for m in fitted.members] + [od, seq]
    shares, logit = blend_shares(parts, WEIGHTS)
    view = arr["view"][arr["view"].index.get_level_values("Season") == season]
    ratings = pd.DataFrame(table[view.to_numpy()], columns=names, index=view.index.get_level_values("TeamID"))
    return pd.concat([pairs.assign(p_a_wins=1 / (1 + np.exp(-logit))), shares], axis=1), ratings


def check_forecast(factors: pd.DataFrame, canonical: pd.DataFrame, season: int) -> float:
    """Largest gap to the canonical probabilities; raises if it is not small."""
    c = canonical[canonical["season"] == season].set_index(["team_a", "team_b"])["p_a_wins"]
    gap = (factors.set_index(["team_a", "team_b"])["p_a_wins"] - c).abs()
    if len(c) != len(factors) or gap.isna().any() or gap.max() > MAX_DRIFT:
        raise ValueError(f"the rebuilt forecast is not the canonical one (largest gap {gap.max():.4f})")
    return float(gap.max())


def matchup(row, stats: pd.DataFrame, names, sd: float) -> dict:
    """One pair, from the favorite's side."""
    flip = row["p_a_wins"] < 0.5
    fav, dog = (row["team_b"], row["team_a"]) if flip else (row["team_a"], row["team_b"])
    p = 1 - row["p_a_wins"] if flip else row["p_a_wins"]
    share = row[FACTORS].astype(float) * (-1 if flip else 1)
    a, b = stats.loc[fav], stats.loc[dog]
    (named, unnamed), (other, _) = reasons(share, a, b), reasons(-share, b, a, 1)
    return {"favorite": int(fav), "underdog": int(dog), "p": round(float(p), 4),
            "margin": round(float(sd * norm.ppf(p)), 1), "why": why(names[fav], names[dog], named, unnamed),
            "reasons": named, "unnamed": unnamed,
            "but": f"The case for {names[dog]}: they {other[0]['text']}." if other else None}


def _played(bracket: SeasonBracket, results: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    """(slot, result row) of every game played, in slot order."""
    games = {frozenset((int(g["WTeamID"]), int(g["LTeamID"]))): g for _, g in results.iterrows()}
    winners, out = {}, []
    for slot, strong, weak in bracket.games:
        g = games.get(frozenset((bracket._side(strong, winners), bracket._side(weak, winners))))
        if g is None:
            raise ValueError(f"no result for {slot}: the tournament is not over")
        winners[slot] = int(g["WTeamID"])
        out.append((slot, g))
    return out


def build_export(factors, ratings, bracket: SeasonBracket, stats, results, names, regions, sd: float,
                 sims: int = 20_000) -> dict:
    season, pairwise = bracket.season, factors[["season", "team_a", "team_b", "p_a_wins"]]
    p, seed = pairwise_prob_fn(pairwise, season), bracket.team_to_seed
    adv = bracket.simulate(p, n=sims).round(4)
    pairs = [matchup(r, stats, names, sd) for _, r in factors.iterrows()]
    at = {frozenset((m["favorite"], m["underdog"])): i for i, m in enumerate(pairs)}
    chalk = bracket.chalk(p)
    side = lambda ref: bracket._side(ref, chalk)

    teams = []
    for t in sorted(bracket.teams, key=lambda t: (-adv.at[t, "Champ"], seed[t])):
        s = stats.loc[t]
        teams.append({"id": t, "name": names[t], "seed": int(seed[t][1:3]), "region": regions[seed[t][0]],
                      "record_vs_division_1": f"{int(s.wins)}-{int(s.losses)}",
                      "stats": {k: None if pd.isna(v) else round(float(v), 3) for k, v in s.items()},
                      "chances": {k: float(v) for k, v in adv.loc[t].items()}})
    games = []
    for slot, g in _played(bracket, results):
        w, l = int(g["WTeamID"]), int(g["LTeamID"])
        i = at[frozenset((w, l))]
        games.append({"slot": slot, "round": ROUND_NAMES[slot_round(slot)], "winner": w, "loser": l,
                      "score": [int(g["WScore"]), int(g["LScore"])], "overtimes": int(g["NumOT"]),
                      "matchup": i, "correct": pairs[i]["favorite"] == w})
    return {
        "meta": {"season": season, "model": MODEL_VERSION, "commit": git_commit(),
                 "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "about": f"Made after the {season} tournament. The model was trained only on data available before "
                          "it, but was designed later, so this is a backtest, not a set of published predictions.",
                 "margin": f"Expected margin in points: {sd:.1f} x the normal quantile of p, fitted on earlier tournaments.",
                 "stats": "Records and per-game stats count regular-season games against Division I opponents only, "
                          "so a record can show fewer wins than the official one.",
                 "factors": LABELS, "games": len(games), "correct": sum(g["correct"] for g in games),
                 "champion": int(games[-1]["winner"])},
        "teams": teams, "games": games,
        "bracket": [{"slot": s, "round": ROUND_NAMES[slot_round(s)], "winner": chalk[s],
                     "matchup": at[frozenset((side(a), side(b)))]} for s, a, b in bracket.games],
        "matchups": pairs,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--season", type=int, default=None)
    ap.add_argument("--reuse", action="store_true", help="rewrite the text from the last run's factors")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)
    canonical = pd.read_csv(CANONICAL)
    season = args.season or int(canonical["season"].max())
    out = Path(args.out_dir or f"output/site_{season}")
    saved = out / "factors.csv", out / "ratings.csv"
    if args.reuse:
        factors, ratings = pd.read_csv(saved[0]), pd.read_csv(saved[1], index_col="TeamID")
    else:
        factors, ratings = fit_factors(season)
        out.mkdir(parents=True, exist_ok=True)
        factors.to_csv(saved[0], index=False)
        ratings.to_csv(saved[1])
    print(f"[site] largest gap to {CANONICAL}: {check_forecast(factors, canonical, season):.5f}")

    data, results = load_raw_data(), load_tourney_results()
    stats = team_stats(season, data["reg_season"], displayed_features(data, season), ratings)
    export = build_export(factors, ratings, load_season_bracket(season), stats, results[results["Season"] == season],
                          data["teams"].set_index("TeamID")["TeamName"].map(display_name), region_names(season),
                          margin_sd(canonical, results, season))
    path = out / f"march-madness-{season}.json"
    path.write_text(json.dumps(export, separators=(",", ":"), allow_nan=False) + "\n", encoding="ascii")
    n = pd.Series([len(m["reasons"]) for m in export["matchups"]]).value_counts().sort_index().to_dict()
    print(f"[site] {export['meta']['correct']} of {export['meta']['games']} games right; matchups by number of reasons: {n}")
    print(f"[site] wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")
    return 0


def displayed_features(data: dict, season: int) -> pd.DataFrame:
    """The two published stats that come from the stage-1 features: the average
    of the public computer rankings and the coach's tournament wins."""
    from src.features.coach import compute_coach_features
    m = data["massey"][data["massey"]["Season"] == season]
    # All results since 1985, not the detailed ones the model reads (2003 on).
    c = compute_coach_features(load_tourney_results(), data["team_coaches"], data["seeds"])
    c = c[c["Season"] == season].set_index("TeamID")["coach_career_wins"]
    return pd.DataFrame({"massey_composite": m.groupby("TeamID")["OrdinalRank"].mean(), "coach_career_wins": c})


if __name__ == "__main__":
    raise SystemExit(main())
